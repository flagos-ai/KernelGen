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


def argmax_triton(x: torch.Tensor) -> torch.Tensor:
    """argmax over the last dim. Ties resolve to the FIRST maximal index (same as torch.argmax). NaN handling is not defined."""
    assert x.is_cuda
    x = x.contiguous()
    N = x.shape[-1]
    lead = x.shape[:-1]
    M = x.numel() // N
    out = torch.empty(M, dtype=torch.int64, device=x.device)
    _argmax_kernel[(M,)](x, out, N, BLOCK_N=1024)
    return out.reshape(lead)
