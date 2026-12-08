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


_STALL_WAVES = (2048, 4096)   # a launch of exactly M*num_warps waves = k * 2048 stalls ~10-12 us on gfx1201 (wave capacity cliff, see hardware-and-triton-rules.md 7e)


def _num_warps(M: int, H: int) -> int:
    """Rule fitted to a 56-shape sweep (nw in 1..16, H 1024..14336, M 1..8192; output/nw_sweep_2026-12-08.log): geomean 1.006x of the best
    per-shape choice, worst shape 1.09x. The previous rule (by M*H) hit the wave-capacity cliff on mid M, up to 4.7x slower than the best choice.
    Few rows (M <= 64): one row per CU at most, latency bound -> 16 warps. Otherwise prefer many warps for wide rows and few for narrow ones, but never a
    configuration whose total wave count M*num_warps is exactly 2048 or 4096."""
    if M <= 64:
        return 16
    pref = (16, 8, 4, 2) if H >= 2880 else (4, 2, 8, 16)
    for nw in pref:
        if M * nw not in _STALL_WAVES:
            return nw
    return pref[-1]


def rms_norm_triton(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    M, H = x.shape
    o = torch.empty_like(x)
    rms_norm_kernel[(M,)](x, w, o, H, eps, BLOCK=triton.next_power_of_2(H), num_warps=_num_warps(M, H))
    return o
