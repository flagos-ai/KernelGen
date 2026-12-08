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

"""layer_norm benchmark following references/gfx1201/benchmark-protocol.md (R9700): graph-mode device time, rotated inputs (touched bytes per
replay > 128 MB where the shape allows), candidates interleaved, min and median. Weight and bias are per-set copies in the pool (same for all candidates).
Baselines: F.layer_norm (strongest, fused aten kernel, bf16 in/out, fp32 stats) and layer_norm_torch (contract baseline: fp32 composite).
Speedup is defined vs F.layer_norm."""
import math
import sys

import torch
import torch.nn.functional as F

from amd_bench import bench, make_pool
from layer_norm_torch import layer_norm_torch
from layer_norm_triton import layer_norm_triton

SHAPES = [(1, 4096), (16, 5120), (64, 2880), (2048, 4096), (4096, 2880), (8192, 4096), (4096, 8192), (16384, 2048)]
EPS = 1e-5


def fused(x, w, b):
    return F.layer_norm(x, (x.shape[-1],), w, b, EPS)


def run_shape(M, H, n=100, cands=None):
    mk = lambda: (torch.randn(M, H, device="cuda", dtype=torch.bfloat16), torch.randn(H, device="cuda", dtype=torch.bfloat16), torch.randn(H, device="cuda", dtype=torch.bfloat16))
    ws = M * H * 2 * 2 + 4 * H                       # x read + y written + w,b
    inner = max(4, min(32, int(math.ceil(160 * 2**20 / ws))))
    pool = make_pool(mk, ws, max_sets=inner)
    x, w, b = pool[0]
    ref = F.layer_norm(x.float(), (H,), w.float(), b.float(), EPS)
    cands = cands or {"torch": layer_norm_torch, "fused": fused, "triton": layer_norm_triton}
    for k, f in cands.items():                       # oracle on every shape before timing
        y = f(x, w, b)
        assert y.shape == x.shape and y.dtype == x.dtype and torch.isfinite(y).all(), k
        assert torch.allclose(y.float(), ref, rtol=3e-2, atol=4e-2), (k, (y.float() - ref).abs().max().item())
    r = bench(cands, pool, n=n, inner=inner, graph=True)
    return r, ws, min(len(pool), inner) * ws / 2**20


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    print(f"# arch={arch} pci_bus={torch.cuda.get_device_properties(0).pci_bus_id} torch={torch.__version__} mode=graph(device time) stat=min/median over {n} samples, interleaved")
    print(f"{'shape':>14} {'ws_MB':>7} {'touch_MB':>8} {'torch_us':>9} {'fused_us':>9} {'triton_us':>10} {'spd_torch':>9} {'spd_fused':>9} {'spd_f_med':>9} {'GB/s':>6} {'spread%':>7}")
    logs, logm = [], []
    for M, H in SHAPES:
        r, ws, touched = run_shape(M, H, n)
        t, f, g = (r[k]["min_ms"] for k in ("torch", "fused", "triton"))
        fm, gm = r["fused"]["median_ms"], r["triton"]["median_ms"]
        logs.append(f / g); logm.append(fm / gm)
        print(f"{str((M, H)):>14} {ws/2**20:7.2f} {touched:8.0f} {t*1e3:9.2f} {f*1e3:9.2f} {g*1e3:10.2f} {t/g:8.2f}x {f/g:8.2f}x {fm/gm:8.2f}x {ws/(g*1e-3)/1e9:6.0f} {r['triton']['spread_pct']:7.1f}")
    print(f"GEOMEAN_SPEEDUP_VS_FUSED={math.exp(sum(math.log(v) for v in logs)/len(logs)):.4f}  (median-based {math.exp(sum(math.log(v) for v in logm)/len(logm)):.4f})")
