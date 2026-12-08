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

"""Guarded single-launch one-pass cumsum (atomic tile ticket + epoch-tagged flags, tiles spin on earlier tiles of their row).
Forward progress: tile ids come from an atomic ticket, so every predecessor of a tile has already started (is resident) - no co-residency requirement
beyond what the ticket order gives.  Guards that make the shared flag/counter workspace safe:
  * eager mode: one workspace per (device, CUDA stream) (at most MAX_STREAM_WS, beyond that -> two-kernel path);
  * CUDA-graph capture: nothing is allocated inside capture; each captured launch takes its OWN slot from a pool pre-allocated outside capture;
    pool not ready / exhausted / launch too big -> two-kernel path (per-call sums buffer, no persistent state);
  * the two-kernel fallback allocates its partial-sum buffer per call (the former per-device cached buffer was shared between streams).
Output dtype == input dtype, fp32 accumulation."""
import os
import threading
import torch
import triton
import triton.language as tl



@triton.jit
def _cumsum_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    """One program per row; inclusive scan of BLOCK_N chunks with a running fp32 carry."""
    row = tl.program_id(0)
    carry = 0.0
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(x_ptr + row * N + offs, mask=mask, other=0).to(tl.float32)
        c = tl.cumsum(x, axis=0) + carry
        tl.store(out_ptr + row * N + offs, c.to(out_ptr.dtype.element_ty), mask=mask)
        carry += tl.sum(x, axis=0)




@triton.jit
def _cumsum_onepass_kernel(x_ptr, out_ptr, ctr_ptr, epoch_ptr, flag_ptr, agg_ptr, N, C, SLICE: tl.constexpr, CP: tl.constexpr):
    """Single-launch chunked scan (1 read + 1 write): tiles take ids from an atomic counter (so every predecessor of a tile has already started),
    publish their fp32 tile sum right after loading, then wait until all earlier tiles of the row have published and add their sums.
    flag value == epoch of the launch (the last tile bumps the epoch and resets the counter, so no zeroing launch is needed)."""
    ep = tl.load(epoch_ptr)
    tid = tl.atomic_add(ctr_ptr, 1, sem="acq_rel", scope="gpu")
    row = tid // C
    c = tid % C
    offs = c * SLICE + tl.arange(0, SLICE)
    m = offs < N
    base = row.to(tl.int64) * N
    x = tl.load(x_ptr + base + offs, mask=m, other=0).to(tl.float32)
    y = tl.cumsum(x, axis=0)
    agg = tl.sum(x, axis=0)
    tl.store(agg_ptr + tid, agg)
    tl.atomic_xchg(flag_ptr + tid, ep, sem="release", scope="gpu")
    k = tl.arange(0, CP)
    pm = k < c
    ready = False
    if c == 0:
        ready = True
    while not ready:
        fl = tl.atomic_add(flag_ptr + row * C + k, 0, mask=pm, sem="acquire", scope="gpu")
        ready = tl.min(tl.where(pm, fl, ep), axis=0) >= ep
    prefix = tl.sum(tl.load(agg_ptr + row * C + k, mask=pm, other=0.0, cache_modifier=".cg"), axis=0)
    tl.store(out_ptr + base + offs, (y + prefix).to(out_ptr.dtype.element_ty), mask=m)
    if tid == tl.num_programs(0) - 1:
        tl.store(epoch_ptr, ep + 1)
        tl.store(ctr_ptr, 0)




@triton.jit
def _chunk_sums_kernel(x_ptr, sums_ptr, N, C, SLICE: tl.constexpr):
    """pass 1: sums[row, c] = sum of slice c (fp32)."""
    pid = tl.program_id(0)
    row = pid // C
    c = pid % C
    offs = c * SLICE + tl.arange(0, SLICE)
    x = tl.load(x_ptr + row.to(tl.int64) * N + offs, mask=offs < N, other=0).to(tl.float32)
    tl.store(sums_ptr + pid, tl.sum(x, axis=0))


@triton.jit
def _chunk_scan_kernel(x_ptr, out_ptr, sums_ptr, N, C, SLICE: tl.constexpr, CP: tl.constexpr):
    """pass 2: out slice = local inclusive scan + (sum of the preceding slices' sums)."""
    pid = tl.program_id(0)
    row = pid // C
    c = pid % C
    k = tl.arange(0, CP)
    prefix = tl.sum(tl.load(sums_ptr + row * C + k, mask=k < c, other=0.0), axis=0)
    offs = c * SLICE + tl.arange(0, SLICE)
    m = offs < N
    base = row.to(tl.int64) * N
    x = tl.load(x_ptr + base + offs, mask=m, other=0).to(tl.float32)
    y = tl.cumsum(x, axis=0) + prefix
    tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=m)




# global kill switch for kernels that wait on other blocks: KERNELGEN_DISABLE_SPIN_KERNELS=1 -> always the two-kernel path
SPIN_KERNELS_ENABLED = os.environ.get("KERNELGEN_DISABLE_SPIN_KERNELS", "0") != "1"
MAX_STREAM_WS = 16
SLOT_COUNT, SLOT_TILES = int(os.environ.get("KERNELGEN_GRAPH_SLOTS", "64")), 16384   # graph slots: tiles per slot (M*C must fit)
_lock = threading.Lock()
_STREAM_WS = {}          # (device, stream handle) -> (ctr, epoch, flags, agg)
_SLOTS = {}              # device -> dict(ctr, ep, flags, agg, next)


def _stream_ws(device, n_tiles):
    key = (device.index, torch.cuda.current_stream(device).cuda_stream)
    w = _STREAM_WS.get(key)
    if w is None or w[2].numel() < n_tiles:
        if w is None and len(_STREAM_WS) >= MAX_STREAM_WS:
            return None
        ctr = w[0] if w else torch.zeros(1, dtype=torch.int32, device=device)       # zero on entry, restored by the kernel
        ep = w[1] if w else torch.ones(1, dtype=torch.int32, device=device)         # launch epoch (monotonic), bumped by the last tile
        n = max(n_tiles, 16384)
        w = _STREAM_WS[key] = (ctr, ep, torch.zeros(n, dtype=torch.int32, device=device), torch.empty(n, dtype=torch.float32, device=device))
    return w


def _ensure_slot_pool(device):
    if device.index not in _SLOTS:
        _SLOTS[device.index] = dict(ctr=torch.zeros(SLOT_COUNT, dtype=torch.int32, device=device), ep=torch.ones(SLOT_COUNT, dtype=torch.int32, device=device),
                                    flags=torch.zeros(SLOT_COUNT * SLOT_TILES, dtype=torch.int32, device=device),
                                    agg=torch.empty(SLOT_COUNT * SLOT_TILES, dtype=torch.float32, device=device), next=0)


def _take_slot(device, n_tiles):
    p = _SLOTS.get(device.index)
    if p is None or n_tiles > SLOT_TILES:
        return None
    with _lock:
        s = p["next"]
        if s >= SLOT_COUNT:
            return None
        p["next"] = s + 1
    t = slice(s * SLOT_TILES, (s + 1) * SLOT_TILES)
    return (p["ctr"][s:s + 1], p["ep"][s:s + 1], p["flags"][t], p["agg"][t])


def _config(M, N):
    if N <= 8192:
        return min(8192, triton.next_power_of_2(N)), 8
    return (16384 if M < 32 else 8192), 16


def cumsum_triton(x: torch.Tensor) -> torch.Tensor:
    """Inclusive cumulative sum over the last dim; fp32 accumulation, output dtype == input dtype (like torch.cumsum for floating dtypes)."""
    assert x.is_cuda
    x = x.contiguous()
    N = x.shape[-1]
    M = x.numel() // N
    out = torch.empty_like(x)
    SLICE, nw = (4096, 4) if N <= 524288 else (16384, 8)      # measured (sweep_iter3_g*.json)
    C = triton.cdiv(N, SLICE)
    if M >= 32 or C > 4096:              # enough rows to fill the 64 CUs with one program per row
        BLOCK_N, nw1 = _config(M, N)
        _cumsum_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N, num_warps=nw1)
        return out
    if not SPIN_KERNELS_ENABLED:
        w = None
    elif torch.cuda.is_current_stream_capturing():
        w = _take_slot(x.device, M * C)
    else:
        _ensure_slot_pool(x.device)
        w = _stream_ws(x.device, M * C)
    if w is None:                        # guard fallback: two kernels, per-call partial sums, no persistent state
        S2, nw2 = 4096, 4
        C2 = triton.cdiv(N, S2)
        sums = torch.empty(M * C2, dtype=torch.float32, device=x.device)
        _chunk_sums_kernel[(M * C2,)](x, sums, N, C2, SLICE=S2, num_warps=nw2)
        _chunk_scan_kernel[(M * C2,)](x, out, sums, N, C2, SLICE=S2, CP=triton.next_power_of_2(C2), num_warps=nw2)
        return out
    ctr, ep, flags, agg = w
    _cumsum_onepass_kernel[(M * C,)](x, out, ctr, ep, flags, agg, N, C, SLICE=SLICE, CP=triton.next_power_of_2(C), num_warps=nw)
    return out
