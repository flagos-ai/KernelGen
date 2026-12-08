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

import torch
import triton
import triton.language as tl


@triton.jit
def mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr, KSTG: tl.constexpr,
              EVEN_K: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    width = GM * num_n
    group = pid // width
    first_m = group * GM
    gsz = min(num_m - first_m, GM)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % width) // gsz
    offs_m = (pid_m * BM + tl.arange(0, BM)) % M          # edge rows/cols wrap; the store is masked
    offs_n = (pid_n * BN + tl.arange(0, BN)) % N
    offs_k = tl.arange(0, BK)
    a_ptrs = a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = b_ptr + offs_k[:, None] * sbk + offs_n[None, :] * sbn
    nk = tl.cdiv(K, BK)
    k0 = (pid_n * KSTG) % nk if KSTG > 0 else 0           # K-stagger: candidate chosen by measurement (helps the [N,K] layout at decode sizes)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(0, nk):
        kb = (i + k0) % nk if KSTG > 0 else i
        kk = kb * BK
        if EVEN_K:
            a = tl.load(a_ptrs + kk * sak)
            b = tl.load(b_ptrs + kk * sbk)
        else:
            a = tl.load(a_ptrs + kk * sak, mask=(offs_k[None, :] + kk) < K, other=0.0)
            b = tl.load(b_ptrs + kk * sbk, mask=(offs_k[:, None] + kk) < K, other=0.0)
        acc = tl.dot(a, b, acc)
    offs_cm = pid_m * BM + tl.arange(0, BM)
    offs_cn = pid_n * BN + tl.arange(0, BN)
    tl.store(c_ptr + offs_cm[:, None] * scm + offs_cn[None, :] * scn, acc.to(tl.bfloat16),
             mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


def _config(M: int, N: int, K: int, nk_layout: bool):
    """(BM, BN, BK, num_warps, num_stages, GROUP_M, KSTG) from the measured sweeps on gfx1201 (graph mode).
    Decode shapes are bandwidth bound: a larger BLOCK_K keeps more bytes in flight (the HIP decode kernels issue many K steps of loads up front).
    NOTE: derived from a few shapes per layout; thresholds are untested on other shapes."""
    if not nk_layout:                                      # row-major [K, N] weight
        if M <= 16:
            return 16, 128, 64, 4, 1, 8, 0
        if M <= 64:
            return 32, 128, 128, 4, 1, 8, 0
        if M <= 128:                                       # BM=32 would re-read B four times here (measured -6% at M=128)
            return 64, 64, 32, 4, 1, 8, 0
        if M <= 256:                                       # mid M: pick the tile so that the tile count fills the 64 CUs (192 rows: 96 tiles instead of 32)
            return 64, 128, 64, 4, 1, 8, 0
        if M < 1024:
            return 128, 128, 64, 8, 2, 8, 0
        return 128, 256, 32, 8, 2, 8, 0
    if M <= 16:                                            # transposed view of an [N, K] weight (F.linear storage)
        return 16, 64, 128, 4, 1, 8, 3
    if M <= 128:
        return 32, 64, 128, 4, 1, 8, 7
    if M <= 256:
        return 64, 64, 64, 4, 1, 8, 0
    if M < 1024:
        return 128, 128, 64, 8, 1, 8, 0
    if N % 128 == 0:
        return 256, 128, 32, 8, 1, 8, 0
    return 128, 128, 64, 8, 1, 4, 3


@triton.jit
def _splitk_kernel(a_ptr, b_ptr, ws_ptr, M, N, K, sam, sak, sbk, sbn, K_PER,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr, FULL: tl.constexpr):
    pid = tl.program_id(0)
    sk = tl.program_id(1)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    width = GM * num_n
    group = pid // width
    first_m = group * GM
    gsz = min(num_m - first_m, GM)
    pid_m = first_m + (pid % gsz)
    pid_n = (pid % width) // gsz
    offs_m = (pid_m * BM + tl.arange(0, BM)) % M
    offs_n = (pid_n * BN + tl.arange(0, BN)) % N
    offs_k = tl.arange(0, BK)
    k_lo = sk * K_PER
    k_hi = tl.minimum(k_lo + K_PER, K)
    a_ptrs = a_ptr + offs_m[:, None] * sam + (k_lo + offs_k)[None, :] * sak
    b_ptrs = b_ptr + (k_lo + offs_k)[:, None] * sbk + offs_n[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in range(k_lo, k_hi, BK):
        if FULL:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            rem = k_hi - kk
            a = tl.load(a_ptrs, mask=offs_k[None, :] < rem, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < rem, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * sak
        b_ptrs += BK * sbk
    offs_cm = pid_m * BM + tl.arange(0, BM)
    offs_cn = pid_n * BN + tl.arange(0, BN)
    tl.store(ws_ptr + sk * M * N + offs_cm[:, None] * N + offs_cn[None, :], acc, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N))


@triton.jit
def _reduce_kernel(ws_ptr, c_ptr, MN, SK: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(SK):
        acc += tl.load(ws_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(c_ptr + offs, acc.to(tl.bfloat16), mask=mask)


SPLITK_MIN_K = 16384      # measured: helps only for very long K (K=27648: +12%); at K~11000 the extra reduce pass costs more than it gains


def _mm_splitk(a, b, SK: int = 4):
    M, K = a.shape
    N = b.shape[1]
    BM, BN, BK = 64, 128, 64
    k_per = -(-(-(-K // SK)) // BK) * BK
    sk_eff = -(-K // k_per)
    ws = torch.empty((sk_eff, M, N), device=a.device, dtype=torch.float32)
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    _splitk_kernel[(triton.cdiv(M, BM) * triton.cdiv(N, BN), sk_eff)](a, b, ws, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), k_per,
                                                                      BM=BM, BN=BN, BK=BK, GM=8, FULL=(K % k_per == 0), num_warps=4, num_stages=1)
    _reduce_kernel[(triton.cdiv(M * N, 1024),)](ws, c, M * N, SK=sk_eff, BLOCK=1024, num_warps=4)
    return c


def mm_triton(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    M, K = a.shape
    K2, N = b.shape
    assert K == K2
    nk_layout = (b.stride(0) == 1 and b.stride(1) != 1)
    if (not nk_layout) and K >= SPLITK_MIN_K and M <= 384:       # row-major weight, very long K, small/mid M (<= 384; measured -11% at M=512): split-K (fp32 partials + reduce)
        return _mm_splitk(a, b)
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    BM, BN, BK, nw, ns, GM, KSTG = _config(M, N, K, nk_layout=(b.stride(0) == 1 and b.stride(1) != 1))
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    mm_kernel[grid](a, b, c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
                    BM=BM, BN=BN, BK=BK, GM=GM, KSTG=KSTG, EVEN_K=(K % BK == 0), num_warps=nw, num_stages=ns)
    return c
