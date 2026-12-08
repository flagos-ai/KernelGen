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

# iter 2 adds the 16-byte alignment hint (AL: H % 8 == 0 but H % 16 != 0; Triton only specialises on divisibility by 16, so H=3000 rows used 16-bit accesses; same technique as softmax iter 4);
# iter 1 (local proposer): num_warps from rows in flight. The 16-warp kernel falls off a dispatch cliff when M * num_warps lands around 2048..4096
# (e.g. (128,4096) w16 14.7 us vs w8 4.0 us; (256,4096) w8 14.7 vs w4 6.5; (512,2880) w4 14.8 vs w16 9.95; see nw_curve_H4096.txt, variants_midM.txt).
# Rule: for M < 512 keep M * num_warps <= 1024 (num_warps >= 4); otherwise the initial per-BLOCK choice.


@triton.jit
def layer_norm_kernel(x, w, b, o, H, eps, BLOCK: tl.constexpr, AL: tl.constexpr):
    r = tl.program_id(0)
    base = r * H
    c = tl.arange(0, BLOCK)
    m = c < H
    if AL:
        base = tl.multiple_of(base, 8)
        m = tl.max_constancy(m, 8)
    v = tl.load(x + base + c, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(v, 0) / H
    d = tl.where(m, v - mean, 0.0)
    var = tl.sum(d * d, 0) / H
    rstd = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w + c, mask=m, other=0.0).to(tl.float32)
    bv = tl.load(b + c, mask=m, other=0.0).to(tl.float32)
    tl.store(o + base + c, (d * rstd * wv + bv).to(tl.bfloat16), mask=m)


def _row_num_warps(M: int, N: int) -> int:
    """num_warps for one-program-per-row kernels (whole row in registers). Swept 2026-12-08 over M in 1..8192 x N in 1024..8192 x nw in 1..16 for softmax and
    layer_norm (see RESULTS.md): 1.007x / 1.013x of the best per-shape choice (worst shape 1.14x); the previous BLOCK-only rule was 1.23x / 1.05x
    (up to 4x) because it landed on the wave-capacity cliff (M*num_warps = 2048, or 4096 for M <= 512, costs ~10-12 us; hardware-and-triton-rules.md 7e)."""
    def stall(nw):
        w = M * nw
        return (w == 2048 and M <= 1024) or (w == 4096 and M <= 512)
    def pick(pref):
        for nw in pref:
            if not stall(nw):
                return nw
        return pref[-1]
    if M <= 8:
        return 16 if N >= 2048 else 8
    if M <= 64:
        return 8
    if M <= 256:
        return pick((8, 4, 2) if N >= 8192 else (4, 8, 2))
    if M <= 1024:
        return pick((8, 4, 2, 16) if N >= 8192 else (4, 2, 8, 1))
    if N <= 2048:
        return 2
    return 4 if (N < 8192 and M < 4096) else 16


def layer_norm_triton(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """layer_norm over the last dim of a [M, H] bf16 tensor with weight and bias (fp32 statistics)."""
    M, H = x.shape
    o = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(H)
    layer_norm_kernel[(M,)](x, w, b, o, H, eps, BLOCK=BLOCK, AL=(H % 8 == 0 and H % 16 != 0), num_warps=_row_num_warps(M, H))
    return o
