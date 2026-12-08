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

"""Guarded single-launch split-row argmax (atomic arrival counter, NO spin-wait: the last-arriving program of a row finalises, so there is no
co-residency or forward-progress requirement).  Guards that make the shared workspace safe:
  * eager mode: one workspace per (device, CUDA stream) - concurrent streams never share a counter (at most MAX_STREAM_WS of them, beyond that -> two-launch);
  * CUDA-graph capture: nothing may be allocated inside a capture (the zero-fill would be captured and the memory would belong to the graph pool), so each
    captured launch takes its OWN slot from a pool pre-allocated outside capture; pool not ready / no slot left / M*C too big -> two-launch kernels (no state);
Ties: FIRST maximal index (torch semantics). NaN out of contract."""
import os
import threading
import torch
import triton
import triton.language as tl



@triton.jit
def _argmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    """One program per row; loops over the row in BLOCK_N chunks and keeps a running (max, index)."""
    row = tl.program_id(0)
    best_val = -float("inf")
    best_idx = 0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + row * N + offs, mask=mask, other=-float("inf")).to(tl.float32)
        local_max = tl.max(x, axis=0)
        local_idx = start + tl.argmax(x, axis=0)
        take = local_max > best_val
        best_val = tl.where(take, local_max, best_val)
        best_idx = tl.where(take, local_idx, best_idx)
    tl.store(out_ptr + row, best_idx.to(tl.int64))


_BIG = tl.constexpr(0x7FFFFFFF)


@triton.jit
def _argmax_split_kernel(x_ptr, out_ptr, pval_ptr, pidx_ptr, cnt_ptr, N, C, TOTAL, SLICE: tl.constexpr, CP: tl.constexpr):
    """Split-row argmax in ONE launch (technique of the library's topk1_kernel): grid = rows*C slices; every program reduces its slice and
    publishes (max, first index); the last-arriving program of a row (atomic counter) reduces the C partials, writes the result and resets the counter."""
    pid = tl.program_id(0)
    if pid < TOTAL:
        row = pid // C
        c = pid % C
        offs = c * SLICE + tl.arange(0, SLICE)
        x = tl.load(x_ptr + row.to(tl.int64) * N + offs, mask=offs < N, other=-float("inf")).to(tl.float32)
        v = tl.max(x, axis=0)
        i = c * SLICE + tl.argmax(x, axis=0)
        tl.store(pval_ptr + pid, v)
        tl.store(pidx_ptr + pid, i)
        # arrival counter: lane-0 vector atomic + reduction, so that `old` is uniform across the workgroup by construction
        # (the scalar-atomic result is broadcast through shared memory by the compiler; the finalize branch contains barriers)
        lane = tl.arange(0, CP)
        oldv = tl.atomic_add(cnt_ptr + row + lane * 0, 1, mask=lane == 0, sem="acq_rel", scope="gpu")
        old = tl.max(tl.where(lane == 0, oldv, -1), axis=0)
        if old == C - 1:
            k = tl.arange(0, CP)
            m = k < C
            pv = tl.load(pval_ptr + row * C + k, mask=m, other=-float("inf"), cache_modifier=".cg")
            pi = tl.load(pidx_ptr + row * C + k, mask=m, other=_BIG, cache_modifier=".cg")
            best = tl.max(pv, axis=0)
            res = tl.min(tl.where(pv == best, pi, _BIG), axis=0)
            tl.store(out_ptr + row, res.to(tl.int64))
            tl.store(cnt_ptr + row, 0)




@triton.jit
def _argmax_stage1(x_ptr, pval_ptr, pidx_ptr, N, C, TOTAL, SLICE: tl.constexpr):
    """stage 1 of the two-launch split-row argmax: one program per (row, slice) writes (max, first index) of its slice."""
    pid = tl.program_id(0)
    if pid < TOTAL:
        row = pid // C
        c = pid % C
        offs = c * SLICE + tl.arange(0, SLICE)
        x = tl.load(x_ptr + row.to(tl.int64) * N + offs, mask=offs < N, other=-float("inf")).to(tl.float32)
        tl.store(pval_ptr + pid, tl.max(x, axis=0))
        tl.store(pidx_ptr + pid, c * SLICE + tl.argmax(x, axis=0))


@triton.jit
def _argmax_stage2(out_ptr, pval_ptr, pidx_ptr, C, CP: tl.constexpr):
    """stage 2: one program per row reduces its C partials (first index among equal maxima)."""
    row = tl.program_id(0)
    k = tl.arange(0, CP)
    m = k < C
    pv = tl.load(pval_ptr + row * C + k, mask=m, other=-float("inf"))
    pi = tl.load(pidx_ptr + row * C + k, mask=m, other=_BIG)
    best = tl.max(pv, axis=0)
    tl.store(out_ptr + row, tl.min(tl.where(pv == best, pi, _BIG), axis=0).to(tl.int64))


def _pad_grid(nb, nw, cap=2048):
    """Port of the library's pad_grid (fg_launch.h): a launch whose total wave count is (almost) exactly k * wave_capacity stalls ~3-4 us
    (R9700: capacity 2048 waves); add idle programs. Measured here only for the exact-multiple case (probe_wave_stall.txt)."""
    W = nb * nw
    win = max(2 * nw, 8)
    k = -(-W // cap)
    if k * cap - W <= win and W >= cap - win:
        return -(-(k * cap) // nw) + 1
    return nb




MAX_STREAM_WS = 16
SLOT_COUNT, SLOT_ROWS, SLOT_PART = int(os.environ.get("KERNELGEN_GRAPH_SLOTS", "64")), 1024, 32768
_lock = threading.Lock()
_STREAM_WS = {}          # (device, stream handle) -> (cnt, pv, pi)
_SLOTS = {}              # device -> dict(cnt, pv, pi, next)


def _stream_ws(device, M, C):
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    ws = _STREAM_WS.get(key)
    if ws is None or ws[0].numel() < M or ws[1].numel() < M * C:
        if ws is None and len(_STREAM_WS) >= MAX_STREAM_WS:
            return None
        cnt = torch.zeros(max(M, 1024), dtype=torch.int32, device=device)     # zero on entry, restored by the kernel
        pv = torch.empty(max(M * C, 8192), dtype=torch.float32, device=device)
        pi = torch.empty(max(M * C, 8192), dtype=torch.int32, device=device)
        ws = _STREAM_WS[key] = (cnt, pv, pi)
    return ws


def _ensure_slot_pool(device):
    if device.index not in _SLOTS:
        _SLOTS[device.index] = dict(cnt=torch.zeros(SLOT_COUNT * SLOT_ROWS, dtype=torch.int32, device=device),
                                    pv=torch.empty(SLOT_COUNT * SLOT_PART, dtype=torch.float32, device=device),
                                    pi=torch.empty(SLOT_COUNT * SLOT_PART, dtype=torch.int32, device=device), next=0)


def _take_slot(device, M, C):
    p = _SLOTS.get(device.index)
    if p is None or M > SLOT_ROWS or M * C > SLOT_PART:
        return None
    with _lock:
        s = p["next"]
        if s >= SLOT_COUNT:
            return None
        p["next"] = s + 1
    return (p["cnt"][s * SLOT_ROWS:(s + 1) * SLOT_ROWS], p["pv"][s * SLOT_PART:(s + 1) * SLOT_PART], p["pi"][s * SLOT_PART:(s + 1) * SLOT_PART])


def _config(M, N):
    """Measured rule (sweep_iter1_g*.json): long rows want a big tile and 16 warps; short rows keep the small tile."""
    if N <= 8192:
        return 2048, 4
    return (16384 if M < 32 else 8192), 16


def argmax_triton(x: torch.Tensor) -> torch.Tensor:
    """argmax over the last dim. Ties resolve to the FIRST maximal index (same as torch.argmax). NaN handling is not defined."""
    assert x.is_cuda
    x = x.contiguous()
    N = x.shape[-1]
    lead = x.shape[:-1]
    M = x.numel() // N
    out = torch.empty(M, dtype=torch.int64, device=x.device)
    if M >= 128 and N <= 65536:
        BLOCK_N, nw = _config(M, N)
        _argmax_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N, num_warps=nw)
        return out.reshape(lead)
    SLICE = 4096
    C = triton.cdiv(N, SLICE)
    nw = 8
    if torch.cuda.is_current_stream_capturing():
        ws = _take_slot(x.device, M, C)
    else:
        _ensure_slot_pool(x.device)
        ws = _stream_ws(x.device, M, C)
    if ws is None:                      # guard fallback: two launches, no persistent state
        pv = torch.empty(M * C, dtype=torch.float32, device=x.device)
        pi = torch.empty(M * C, dtype=torch.int32, device=x.device)
        _argmax_stage1[(_pad_grid(M * C, nw),)](x, pv, pi, N, C, M * C, SLICE=SLICE, num_warps=nw)
        _argmax_stage2[(M,)](out, pv, pi, C, CP=triton.next_power_of_2(C), num_warps=1)
        return out.reshape(lead)
    cnt, pv, pi = ws
    _argmax_split_kernel[(_pad_grid(M * C, nw),)](x, out, pv, pi, cnt, N, C, M * C, SLICE=SLICE, CP=triton.next_power_of_2(C), num_warps=nw)
    return out.reshape(lead)
