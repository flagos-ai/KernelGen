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

"""rms_norm benchmark following references/gfx1201/benchmark-protocol.md (R9700): rotated inputs, interleaved, graph-mode device time,
two baselines (eager composite from rms_norm_torch.py = contract baseline; F.rms_norm = strongest baseline)."""
import math
import sys

import torch
import torch.nn.functional as F

from amd_bench import bench, make_pool
from rms_norm_torch import rms_norm_torch
from rms_norm_triton import rms_norm_triton

SHAPES = [(1, 4096), (64, 4096), (2048, 4096), (8192, 4096), (8192, 8192)]
EPS = 1e-6


def fused(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, EPS)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    print(f"# arch={arch} torch={torch.__version__} mode=graph(device time) cache_mode=rotated(pool>192MB) stat=min/median over {n} samples, interleaved")
    print(f"{'shape':>14} {'ws_MB':>7} {'sets':>4} {'torch_us':>9} {'fused_us':>9} {'triton_us':>10} {'spd_torch':>9} {'spd_fused':>9} {'GB/s':>6} {'spread%':>7}")
    logs = []
    for M, H in SHAPES:
        mk = lambda: (torch.randn(M, H, device="cuda", dtype=torch.bfloat16), torch.randn(H, device="cuda", dtype=torch.bfloat16))
        ws = M * H * 2 * 2
        pool = make_pool(mk, ws)
        r = bench({"torch": rms_norm_torch, "fused": fused, "triton": rms_norm_triton}, pool, n=n, inner=20 if ws < (1 << 22) else 4, graph=True)
        t, f, g = (r[k]["min_ms"] for k in ("torch", "fused", "triton"))
        logs.append(f / g)
        print(f"{str((M, H)):>14} {ws/2**20:7.2f} {len(pool):4d} {t*1e3:9.2f} {f*1e3:9.2f} {g*1e3:10.2f} {t/g:8.2f}x {f/g:8.2f}x {ws/(g*1e-3)/1e9:6.0f} {r['triton']['spread_pct']:7.1f}")
    print(f"GEOMEAN_SPEEDUP_VS_FUSED={math.exp(sum(math.log(v) for v in logs)/len(logs)):.4f}")
