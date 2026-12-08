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
def layer_norm_kernel(x, w, b, o, H, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < H
    v = tl.load(x + r * H + c, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(v, 0) / H
    d = tl.where(m, v - mean, 0.0)
    var = tl.sum(d * d, 0) / H
    rstd = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w + c, mask=m, other=0.0).to(tl.float32)
    bv = tl.load(b + c, mask=m, other=0.0).to(tl.float32)
    tl.store(o + r * H + c, (d * rstd * wv + bv).to(tl.bfloat16), mask=m)


def layer_norm_triton(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """layer_norm over the last dim of a [M, H] bf16 tensor with weight and bias (fp32 statistics)."""
    M, H = x.shape
    o = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(H)
    num_warps = 4
    if BLOCK >= 2048:
        num_warps = 8
    if BLOCK >= 4096:
        num_warps = 16
    layer_norm_kernel[(M,)](x, w, b, o, H, eps, BLOCK=BLOCK, num_warps=num_warps)
    return o
