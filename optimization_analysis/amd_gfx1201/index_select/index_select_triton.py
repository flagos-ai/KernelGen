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
def _index_select_kernel(table_ptr, idx_ptr, out_ptr, n, D, BLOCK_D: tl.constexpr):
    """grid = (num_indices (+ idle pad programs), cdiv(D, BLOCK_D)): each program copies one BLOCK_D slice of one selected row."""
    i = tl.program_id(0)
    if i < n:
        j = tl.program_id(1)
        row = tl.load(idx_ptr + i).to(tl.int64)
        offs = j * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = offs < D
        v = tl.load(table_ptr + row * D + offs, mask=mask)
        tl.store(out_ptr + i.to(tl.int64) * D + offs, v, mask=mask)


def _pad_rows(n, nk, nw, cap=2048, margin=64):
    """Port of the library's pad_grid (fg_launch.h, also used by its vocab_parallel_embedding launch): a launch whose total wave count is close to
    k * wave_capacity (R9700: 2048 waves) stalls ~8-11 us; add idle programs so that the total moves PAST the multiple by `margin` waves.
    History: iteration 2 added one row (landed on 2048 again for nk=2); iteration 3 moved past the multiple by one row; the 2026-12-08 scan
    (see RESULTS.md) showed the stall window is wider than that: n=2040 (1 wave per row) stalled with up to 16 idle rows and
    n=512 with 4 warps still lost 30% with one; a margin of 64 waves fixes every probed case (spike 4.8x -> 1.04x) at a cost of 64 idle waves."""
    W = n * nk * nw
    k = -(-W // cap)
    for kk in (k, k + 1):
        if kk * cap - margin <= W <= kk * cap + 8:
            return -(-(kk * cap + margin - W) // (nk * nw))
    return 0


def _config(n, D, esize):
    """Technique of the library's vocab_parallel_embedding (ve_kernel): few tokens -> split every row over several programs of 4 KB (fills the GPU);
    many tokens (>= 256) -> one program per row (fewer programs, whole row in flight)."""
    full = triton.next_power_of_2(D)
    block = min(full, 8192) if n >= 256 else min(full, 4096 // esize)
    return block, (4 if block >= 1024 else 2 if block >= 256 else 1)


def index_select_triton(table: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """torch.index_select(table, 0, index) for a 2-D table. Indices must lie in [0, table.shape[0]) (out-of-range is undefined; torch raises)."""
    assert dim == 0 and table.dim() == 2 and index.dim() == 1
    table = table.contiguous()
    V, D = table.shape
    n = index.numel()
    out = torch.empty((n, D), dtype=table.dtype, device=table.device)
    BLOCK_D, nw = _config(n, D, table.element_size())
    nk = triton.cdiv(D, BLOCK_D)
    _index_select_kernel[(n + _pad_rows(n, nk, nw), nk)](table, index, out, n, D, BLOCK_D=BLOCK_D, num_warps=nw)
    return out
