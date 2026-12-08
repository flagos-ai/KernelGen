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
def rms_norm_kernel(x, w, o, H, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < H
    v = tl.load(x + r * H + c, mask=m, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(v * v, 0) / H + eps)
    tl.store(o + r * H + c, (v * inv * tl.load(w + c, mask=m).to(tl.float32)).to(tl.bfloat16), mask=m)


def rms_norm_triton(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    M, H = x.shape
    o = torch.empty_like(x)
    rms_norm_kernel[(M,)](x, w, o, H, eps, BLOCK=triton.next_power_of_2(H))
    return o
