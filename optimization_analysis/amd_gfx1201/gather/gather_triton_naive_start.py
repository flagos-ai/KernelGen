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
def _gather_kernel(x_ptr, idx_ptr, out_ptr, V, K, BLOCK_K: tl.constexpr):
    """out[r, k] = x[r, idx[r, k]]; grid = (rows, cdiv(K, BLOCK_K))."""
    r = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1)
    offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = offs < K
    idx = tl.load(idx_ptr + r * K + offs, mask=mask, other=0).to(tl.int64)
    v = tl.load(x_ptr + r * V + idx, mask=mask)
    tl.store(out_ptr + r * K + offs, v, mask=mask)


def gather_triton(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """torch.gather(x, -1, index) for 2-D x[R, V] and index[R, K]. Indices must lie in [0, V) (out-of-range is undefined; torch raises)."""
    assert x.dim() == 2 and index.dim() == 2 and x.shape[0] == index.shape[0]
    x = x.contiguous()
    index = index.contiguous()
    R, V = x.shape
    K = index.shape[1]
    out = torch.empty((R, K), dtype=x.dtype, device=x.device)
    BLOCK_K = 128
    _gather_kernel[(R, triton.cdiv(K, BLOCK_K))](x, index, out, V, K, BLOCK_K=BLOCK_K)
    return out
