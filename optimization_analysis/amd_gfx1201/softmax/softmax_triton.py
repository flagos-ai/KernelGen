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

# GUARDED variant: cooperative single-launch path with per-stream / per-captured-launch workspaces and fallback to the split path (see softmax_coop).
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)

# iter 5 replaces tl.exp2((x) * LOG2E) by tl.exp2(x * LOG2E) and the per-element fp32 division by a multiply with 1/sum (VALU lines of the loop kernel 1003 -> 557, probe3_exp_variants.txt); iter 4 adds the 16-byte alignment hint to the whole-row kernel (AL: N % 8 == 0 but N % 16 != 0; Triton only specialises args on divisibility by 16, so N=3000 rows were read/written with 16 x u16/b16 accesses; multiple_of(r*N, 8) + max_constancy(mask, 8) gives b128, see probe_hint.txt); iter 3 adds a single-launch cooperative path (softmax_coop: row slice in registers, global arrive/depart counters, spin barrier; HIP wrs_coop technique); iter 2 adds the split-row two-kernel path (see softmax_split); iter 1 (local proposer): rows wider than ROWREG_MAX no longer keep the whole row in registers (BLOCK=next_pow2(N) spilled 134/556 VGPRs
# at N=128256/152064); they stream the row in TILE-sized pieces: pass 1 online (max, sum-exp) per lane, pass 2 re-read (L2/IC hit) and write.
ROWREG_MAX = 8192


@triton.jit
def softmax_kernel(x, o, N, BLOCK: tl.constexpr, AL: tl.constexpr):
    r = tl.program_id(0)
    base = r * N
    c = tl.arange(0, BLOCK)
    m = c < N
    if AL:
        base = tl.multiple_of(base, 8)
        m = tl.max_constancy(m, 8)
    v = tl.load(x + base + c, mask=m, other=-float("inf")).to(tl.float32)
    v = v - tl.max(v, 0)
    e = tl.exp2(v * LOG2E)
    tl.store(o + base + c, (e * (1.0 / tl.sum(e, 0))).to(tl.bfloat16), mask=m)


@triton.jit
def softmax_loop_kernel(x, o, N, TILE: tl.constexpr):
    r = tl.program_id(0)
    xr = x + r * N
    orow = o + r * N
    m = tl.full([TILE], value=float("-inf"), dtype=tl.float32)
    z = tl.zeros([TILE], dtype=tl.float32)
    for off in range(0, N, TILE):
        c = off + tl.arange(0, TILE)
        v = tl.load(xr + c, mask=c < N, other=-float("inf")).to(tl.float32)
        mn = tl.maximum(m, v)
        z = tl.where(mn == float("-inf"), z, z * tl.exp2((m - mn) * LOG2E) + tl.exp2((v - mn) * LOG2E))  # all -inf lanes keep z=0 (exp(-inf - -inf) is nan)
        m = mn
    mm = tl.max(m, 0)
    zz = tl.sum(tl.where(m == float("-inf"), 0.0, z * tl.exp2((m - mm) * LOG2E)), 0)
    inv = 1.0 / zz
    for off in range(0, N, TILE):
        c = off + tl.arange(0, TILE)
        v = tl.load(xr + c, mask=c < N, other=-float("inf")).to(tl.float32)
        tl.store(orow + c, (tl.exp2((v - mm) * LOG2E) * inv).to(tl.bfloat16), mask=c < N)


@triton.jit
def softmax_split_partial_kernel(x, part_m, part_z, N, S, TILE: tl.constexpr):
    """pass 1 of the split-row softmax: block b of row r reduces tiles b, b+S, ... to one (max, sum-exp) pair."""
    b = tl.program_id(0)
    r = tl.program_id(1)
    xr = x + r * N
    m = tl.full([TILE], value=float("-inf"), dtype=tl.float32)
    z = tl.zeros([TILE], dtype=tl.float32)
    for off in range(b * TILE, N, S * TILE):
        c = off + tl.arange(0, TILE)
        v = tl.load(xr + c, mask=c < N, other=-float("inf")).to(tl.float32)
        mn = tl.maximum(m, v)
        z = tl.where(mn == float("-inf"), z, z * tl.exp2((m - mn) * LOG2E) + tl.exp2((v - mn) * LOG2E))
        m = mn
    mm = tl.max(m, 0)
    zz = tl.sum(tl.where(m == float("-inf"), 0.0, z * tl.exp2((m - mm) * LOG2E)), 0)
    tl.store(part_m + r * S + b, mm)
    tl.store(part_z + r * S + b, zz)


@triton.jit
def softmax_split_norm_kernel(x, o, part_m, part_z, N, S, TILE: tl.constexpr, TILE_B: tl.constexpr):
    """pass 2: every block merges the S partials of its row (a few hundred bytes, cache-resident), then normalises its tiles."""
    b = tl.program_id(0)
    r = tl.program_id(1)
    sb = tl.arange(0, TILE_B)
    pm = tl.load(part_m + r * S + sb, mask=sb < S, other=-float("inf"))
    pz = tl.load(part_z + r * S + sb, mask=sb < S, other=0.0)
    mm = tl.max(pm, 0)
    zz = tl.sum(tl.where(pm == float("-inf"), 0.0, pz * tl.exp2((pm - mm) * LOG2E)), 0)
    inv = 1.0 / zz
    xr = x + r * N
    orow = o + r * N
    for off in range(b * TILE, N, S * TILE):
        c = off + tl.arange(0, TILE)
        v = tl.load(xr + c, mask=c < N, other=-float("inf")).to(tl.float32)
        tl.store(orow + c, (tl.exp2((v - mm) * LOG2E) * inv).to(tl.bfloat16), mask=c < N)


def softmax_split(x, o, S, TILE, nw):
    M, N = x.shape
    part = torch.empty((2, M * S), device=x.device, dtype=torch.float32)
    softmax_split_partial_kernel[(S, M)](x, part[0], part[1], N, S, TILE=TILE, num_warps=nw)
    softmax_split_norm_kernel[(S, M)](x, o, part[0], part[1], N, S, TILE=TILE, TILE_B=triton.next_power_of_2(S), num_warps=nw)
    return o


@triton.jit
def softmax_coop_kernel(x, o, cnt, part_m, part_z, N, S, T: tl.constexpr, TILE_B: tl.constexpr):
    """Single launch: block b of row r keeps its T-element slice in registers, publishes (max, sum-exp), spins until all S blocks of the row
    have arrived, merges the S partials and writes. Needs all M*S blocks co-resident (the wrapper caps M*S at 128) and a zero-initialised
    counter pair per row, which the last block to depart restores to zero (so the workspace is reusable on one stream, also under graph replay)."""
    b = tl.program_id(0)
    r = tl.program_id(1)
    c = b * T + tl.arange(0, T)
    msk = c < N
    v = tl.load(x + r * N + c, mask=msk, other=-float("inf")).to(tl.float32)
    lm = tl.max(v, 0)
    ls = tl.sum(tl.where(v == float("-inf"), 0.0, tl.exp2((v - lm) * LOG2E)), 0)
    tl.store(part_m + r * S + b, lm)
    tl.store(part_z + r * S + b, ls)
    arrive = cnt + 2 * r
    tl.atomic_add(arrive, 1, sem="release", scope="gpu")
    while tl.atomic_add(arrive, 0, sem="acquire", scope="gpu") < S:
        pass
    sb = tl.arange(0, TILE_B)
    pm = tl.load(part_m + r * S + sb, mask=sb < S, other=-float("inf"), volatile=True)
    pz = tl.load(part_z + r * S + sb, mask=sb < S, other=0.0, volatile=True)
    gm = tl.max(pm, 0)
    gz = tl.sum(tl.where(pm == float("-inf"), 0.0, pz * tl.exp2((pm - gm) * LOG2E)), 0)
    d = tl.atomic_add(cnt + 2 * r + 1, 1, sem="acq_rel", scope="gpu")
    if d == S - 1:
        tl.store(arrive, 0)
        tl.store(cnt + 2 * r + 1, 0)
    tl.store(o + r * N + c, (tl.exp2((v - gm) * LOG2E) * (1.0 / gz)).to(tl.bfloat16), mask=msk)


import os
import threading
# global kill switch for kernels that wait on other blocks: KERNELGEN_DISABLE_SPIN_KERNELS=1 -> always the two-kernel split path
SPIN_KERNELS_ENABLED = os.environ.get("KERNELGEN_DISABLE_SPIN_KERNELS", "0") != "1"
MAX_STREAM_WS = 16
SLOT_COUNT = int(os.environ.get("KERNELGEN_GRAPH_SLOTS", "64"))
_lock = threading.Lock()
_STREAM_WS = {}          # (device, stream handle) -> (cnt, part)
_SLOTS = {}              # device -> dict(cnt, part, next)
# GUARDS for the cooperative (spin-barrier) kernel: (1) all M*S blocks must be co-resident: M*S <= 128 blocks (64 CUs, capacity 2048 waves) enforced by the caller;
# (2) the arrive/depart counters are per (device, CUDA stream) in eager mode, and per captured launch (pre-allocated slot) under graph capture;
# no slot / too many streams -> caller falls back to the two-kernel split path (no cross-block waiting).


def _coop_ws(dev):
    if torch.cuda.is_current_stream_capturing():
        p = _SLOTS.get(dev.index)
        if p is None:
            return None
        with _lock:
            s = p["next"]
            if s >= SLOT_COUNT:
                return None
            p["next"] = s + 1
        return p["cnt"][s], p["part"][s]
    if dev.index not in _SLOTS:
        _SLOTS[dev.index] = dict(cnt=torch.zeros((SLOT_COUNT, 64), dtype=torch.int32, device=dev), part=torch.empty((SLOT_COUNT, 2, 64 * 64), dtype=torch.float32, device=dev), next=0)
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    w = _STREAM_WS.get(key)
    if w is None:
        if len(_STREAM_WS) >= MAX_STREAM_WS:
            return None
        w = _STREAM_WS[key] = (torch.zeros(64, dtype=torch.int32, device=dev), torch.empty((2, 64 * 64), dtype=torch.float32, device=dev))
    return w


def softmax_coop(x, o, S, nw):
    """returns None when the guards do not allow the cooperative kernel"""
    M, N = x.shape
    w = _coop_ws(x.device) if SPIN_KERNELS_ENABLED else None
    if w is None:
        return None
    cnt, part = w
    T = triton.next_power_of_2(triton.cdiv(N, S))
    softmax_coop_kernel[(S, M)](x, o, cnt, part[0], part[1], N, S, T=T, TILE_B=triton.next_power_of_2(S), num_warps=nw)
    return o


LOOP_TILE, LOOP_WARPS = 8192, 16   # from sweep_loop.py (TILE x num_warps on the 3 vocab shapes): T8192 w16 best or within 1% on all three
SPLIT_MAX_M, SPLIT_TILE, SPLIT_WARPS = 16, 2048, 8   # from sweep_split*.py: split-row wins at M<=16 (1.26x at M=16, 2.2-4x at M=1..8), ties at M>=32


COOP_MAX_M, COOP_WARPS, COOP_MAX_T = 8, 8, 16384   # from sweep_coop.py: S64w8 4.96us (M=1), S16w8 8.26us (M=8); T/(32*8) <= 64 elements per lane


def _row_num_warps(M: int, N: int) -> int:
    """num_warps for one-program-per-row kernels (whole row in registers). Swept 2026-12-08 over M in 1..8192 x N in 1024..8192 x nw in 1..16 for softmax and
    layer_norm (see RESULTS.md): 1.007x / 1.013x of the best per-shape choice (worst shape 1.14x); the previous BLOCK-only rule was 1.23x / 1.05x
    (up to 4x) because it landed on the wave-capacity cliff (M*num_warps = 2048, or 4096 for M <= 512, costs ~10-12 us; hardware-and-triton-rules.md 7e)."""
    def stall(nw):
        w = M * nw
        return (w == 2048 and M <= 1024) or (w == 4096 and M <= 512)
    def pick(pref):
        for nw in pref:
            if not stall(nw):
                return nw
        return pref[-1]
    if M <= 8:
        return 16 if N >= 2048 else 8
    if M <= 64:
        return 8
    if M <= 256:
        return pick((8, 4, 2) if N >= 8192 else (4, 8, 2))
    if M <= 1024:
        return pick((8, 4, 2, 16) if N >= 8192 else (4, 2, 8, 1))
    if N <= 2048:
        return 2
    return 4 if (N < 8192 and M < 4096) else 16


def _pow2_floor(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def softmax_triton(x: torch.Tensor) -> torch.Tensor:
    """softmax over the last dim of a [M, N] bf16 tensor (fp32 accumulation)."""
    M, N = x.shape
    o = torch.empty_like(x)
    if N > ROWREG_MAX:
        if M <= SPLIT_MAX_M:
            S = _pow2_floor(min(64, 128 // M))     # ~128 blocks in flight; the S x num_warps landscape has cliffs (S=32,w8 at M=8: 2.5x slower), see sweep_split_b.txt
            if M <= COOP_MAX_M and triton.next_power_of_2(triton.cdiv(N, S)) <= COOP_MAX_T:
                r = softmax_coop(x, o, S, COOP_WARPS)   # single launch, slice in registers (<= 64 elements per lane); None -> guards say no
                if r is not None:
                    return r
            while S > 2 and S * SPLIT_TILE > 2 * N:
                S //= 2
            return softmax_split(x, o, S, SPLIT_TILE, SPLIT_WARPS)
        softmax_loop_kernel[(M,)](x, o, N, TILE=LOOP_TILE, num_warps=LOOP_WARPS)
        return o
    BLOCK = triton.next_power_of_2(N)
    num_warps = _row_num_warps(M, N)
    softmax_kernel[(M,)](x, o, N, BLOCK=BLOCK, AL=(N % 8 == 0 and N % 16 != 0), num_warps=num_warps)
    return o
