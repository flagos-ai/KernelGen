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
def _gather_kernel(x_ptr, idx_ptr, out_ptr, R, V, K, BLOCK_K: tl.constexpr):
    """out[r, k] = x[r, idx[r, k]]; grid = (rows (+ idle pad rows), cdiv(K, BLOCK_K))."""
    r = tl.program_id(0).to(tl.int64)
    if r < R:
        kb = tl.program_id(1)
        offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs < K
        idx = tl.load(idx_ptr + r * K + offs, mask=mask, other=0).to(tl.int64)
        v = tl.load(x_ptr + r * V + idx, mask=mask)
        tl.store(out_ptr + r * K + offs, v, mask=mask)


def _pad_rows(R, nk, nw, cap=2048):
    """Port of the library's pad_grid (fg_launch.h): a launch whose total wave count is (almost) exactly k * wave_capacity (R9700: 2048 waves) stalls
    ~10 us; add idle rows of programs so that the total moves PAST the multiple (iteration 2 added exactly one row, which lands on k*2048 again when nk > 1)."""
    W = R * nk * nw
    win = max(2 * nw, 8)
    k = -(-W // cap)
    if k * cap - W <= win and W >= cap - win:
        return (k * cap - W) // (nk * nw) + 1
    return 0


def _config(R, K):
    """Measured rule (sweep_iter1b_g*.json; rule re-derived after the first threshold failed on held-out dense shapes): many dense-ish rows want
    large tiles (more gathers in flight per program); small K / few rows are launch-bound and keep the small tile."""
    if R >= 128 and K >= 2048:
        return min(4096, triton.next_power_of_2(K) // 4), 8
    return 128, 4


def gather_triton(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """torch.gather(x, -1, index) for 2-D x[R, V] and index[R, K]. Indices must lie in [0, V) (out-of-range is undefined; torch raises)."""
    assert x.dim() == 2 and index.dim() == 2 and x.shape[0] == index.shape[0]
    x = x.contiguous()
    index = index.contiguous()
    R, V = x.shape
    K = index.shape[1]
    out = torch.empty((R, K), dtype=x.dtype, device=x.device)
    BLOCK_K, nw = _config(R, K)
    nk = triton.cdiv(K, BLOCK_K)
    _gather_kernel[(R + _pad_rows(R, nk, nw), nk)](x, index, out, R, V, K, BLOCK_K=BLOCK_K, num_warps=nw)
    return out
