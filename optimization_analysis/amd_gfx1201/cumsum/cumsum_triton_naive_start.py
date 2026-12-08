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


def cumsum_triton(x: torch.Tensor) -> torch.Tensor:
    """Inclusive cumulative sum over the last dim; fp32 accumulation, output dtype == input dtype (like torch.cumsum for floating dtypes)."""
    assert x.is_cuda
    x = x.contiguous()
    N = x.shape[-1]
    M = x.numel() // N
    out = torch.empty_like(x)
    _cumsum_kernel[(M,)](x, out, N, BLOCK_N=1024)
    return out
