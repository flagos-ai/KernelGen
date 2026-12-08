# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_decode_kernel(q_ptr, k_ptr, v_ptr, acc_ptr, ml_ptr, o_ptr, S, S_PER, scale, Hq,
                       sqb, sqh, skb, skh, sks, svb, svh, svs, sob, soh,
                       G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr, FINAL: tl.constexpr):
    """One program = (batch, kv head, split): K/V are read ONCE for all G query heads of the group (tl.dot with the group padded to GP rows)."""
    b = tl.program_id(0)
    hk = tl.program_id(1)
    sp = tl.program_id(2)
    nsp = tl.num_programs(2)
    offs_g = tl.arange(0, GP)
    gm = offs_g < G
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + b * sqb + (hk * G + offs_g)[:, None] * sqh + offs_d[None, :], mask=gm[:, None], other=0.0)
    m_i = tl.full((GP,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((GP,), dtype=tl.float32)
    acc = tl.zeros((GP, D), dtype=tl.float32)
    lo = sp * S_PER
    hi = tl.minimum(lo + S_PER, S)
    for start in range(lo, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask = offs_n < hi
        k = tl.load(k_ptr + b * skb + hk * skh + offs_n[:, None] * sks + offs_d[None, :], mask=mask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(mask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + b * svb + hk * svh + offs_n[:, None] * svs + offs_d[None, :], mask=mask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    if FINAL:
        out = acc / l_i[:, None]
        tl.store(o_ptr + b * sob + (hk * G + offs_g)[:, None] * soh + offs_d[None, :], out.to(tl.bfloat16), mask=gm[:, None])
    else:
        idx = (b * Hq + hk * G + offs_g) * nsp + sp
        tl.store(acc_ptr + idx[:, None] * D + offs_d[None, :], acc, mask=gm[:, None])
        tl.store(ml_ptr + idx * 2, m_i, mask=gm)
        tl.store(ml_ptr + idx * 2 + 1, l_i, mask=gm)


@triton.jit
def _reduce_kernel(acc_ptr, ml_ptr, o_ptr, sob, soh, NSP: tl.constexpr, SP_POW2: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    base = (b * tl.num_programs(1) + h) * NSP
    offs_s = tl.arange(0, SP_POW2)
    sm = offs_s < NSP
    m = tl.load(ml_ptr + (base + offs_s) * 2, mask=sm, other=float("-inf"))
    l = tl.load(ml_ptr + (base + offs_s) * 2 + 1, mask=sm, other=0.0)
    m_max = tl.max(m, 0)
    w = tl.exp(m - m_max)
    offs_d = tl.arange(0, D)
    acc = tl.load(acc_ptr + (base + offs_s)[:, None] * D + offs_d[None, :], mask=sm[:, None], other=0.0)
    out = tl.sum(w[:, None] * acc, axis=0) / tl.sum(w * l, 0)
    tl.store(o_ptr + b * sob + h * soh + offs_d, out.to(tl.bfloat16))


TARGET_PROGRAMS = 64          # one program per CU (64 CUs on R9700); per-shape sweeps (attn_sweep, 26 shapes) put the best split at B*Hkv*sp ~ 64..128
MAX_SPLITS = 32


def _num_splits(B: int, Hkv: int, S: int, block_n: int = 64) -> int:
    """Flash-decoding split count: enough programs to occupy the CUs (B*Hkv*sp ~ TARGET_PROGRAMS), at least one K/V block per split.
    History: the first version required >= 512 rows per split and a 128-program target; it left (1,32,8,1000) at 1 split (8 programs) and cost 10-25% on
    D=64 rows. The sweep showed the optimum does not depend on rows per split (S=600 still wants 8 splits) but on the program count."""
    return max(1, min(-(-TARGET_PROGRAMS // (B * Hkv)), MAX_SPLITS, -(-S // block_n)))


def attn_triton(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    B, Hq, D = q.shape
    _, Hkv, S, _ = k.shape
    G = Hq // Hkv
    GP = max(16, triton.next_power_of_2(G))
    o = torch.empty_like(q)
    BLOCK_N = 64
    sp = _num_splits(B, Hkv, S, BLOCK_N)
    s_per = -(-(-(-S // sp)) // BLOCK_N) * BLOCK_N
    sp = -(-S // s_per)                  # drop empty trailing splits (sp * s_per may exceed S by up to a few blocks)
    scale = 1.0 / math.sqrt(D)
    strides = (q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1))
    if sp == 1:
        _gqa_decode_kernel[(B, Hkv, 1)](q, k, v, o, o, o, S, s_per, scale, Hq, *strides, G=G, GP=GP, D=D, BLOCK_N=BLOCK_N, FINAL=True)
        return o
    acc = torch.empty((B, Hq, sp, D), device=q.device, dtype=torch.float32)
    ml = torch.empty((B, Hq, sp, 2), device=q.device, dtype=torch.float32)
    _gqa_decode_kernel[(B, Hkv, sp)](q, k, v, acc, ml, o, S, s_per, scale, Hq, *strides, G=G, GP=GP, D=D, BLOCK_N=BLOCK_N, FINAL=False)
    _reduce_kernel[(B, Hq)](acc, ml, o, o.stride(0), o.stride(1), NSP=sp, SP_POW2=triton.next_power_of_2(sp), D=D)
    return o
