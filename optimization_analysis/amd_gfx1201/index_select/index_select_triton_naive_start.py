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
def _index_select_kernel(table_ptr, idx_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    """grid = (num_indices, cdiv(D, BLOCK_D)): each program copies one BLOCK_D slice of one selected row."""
    i = tl.program_id(0)
    j = tl.program_id(1)
    row = tl.load(idx_ptr + i).to(tl.int64)
    offs = j * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    v = tl.load(table_ptr + row * D + offs, mask=mask)
    tl.store(out_ptr + i.to(tl.int64) * D + offs, v, mask=mask)


def index_select_triton(table: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """torch.index_select(table, 0, index) for a 2-D table. Indices must lie in [0, table.shape[0]) (out-of-range is undefined; torch raises)."""
    assert dim == 0 and table.dim() == 2 and index.dim() == 1
    table = table.contiguous()
    V, D = table.shape
    n = index.numel()
    out = torch.empty((n, D), dtype=table.dtype, device=table.device)
    BLOCK_D = 1024
    _index_select_kernel[(n, triton.cdiv(D, BLOCK_D))](table, index, out, D, BLOCK_D=BLOCK_D)
    return out
