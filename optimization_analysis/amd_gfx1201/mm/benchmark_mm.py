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

"""mm benchmark following references/gfx1201/benchmark-protocol.md (R9700): rotated inputs, interleaved, graph-mode device time,
strongest baseline = torch.mm (hipBLASLt), two weight layouts, roofline efficiency and baseline-health columns."""
import math
import sys

import torch

from amd_bench import bench, make_pool
from mm_torch import mm_torch
from mm_triton import mm_triton

# (M, N, K, label): decode GEMV-like and prefill GEMM shapes of LLM linears
SHAPES = [(8, 6144, 4096, "decode qkv"), (64, 4096, 14336, "decode mlp_down"), (2048, 5120, 2880, "prefill qkv"),
          (2048, 4096, 14336, "prefill mlp_down"), (8192, 2880, 4096, "prefill o")]


def ceilings():
    n = 512 * 2**20 // 2
    x = torch.empty(n, device="cuda", dtype=torch.bfloat16).normal_()
    p = make_pool(lambda: (torch.empty(n, device="cuda", dtype=torch.bfloat16).normal_(),), n * 2, pool_mb=400)
    bw = n * 2 / (bench({"s": lambda a: a.sum()}, p, n=20)["s"]["min_ms"] * 1e-3) / 1e9
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t = bench({"mm": mm_torch}, [(a, b)], n=20, inner=1)["mm"]["min_ms"] * 1e-3
    return bw, 2 * 4096**3 / t / 1e12


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    bw, peak = ceilings()
    print(f"# arch={arch} torch={torch.__version__} mode=graph(device time) cache_mode=rotated stat=min over {n} samples interleaved; "
          f"measured ceilings: read {bw:.0f} GB/s, mm {peak:.0f} TFLOP/s (4096^3)")
    print(f"{'layout':>6} {'shape':>22} {'ws_MB':>7} {'torch_us':>9} {'triton_us':>10} {'spd':>6} {'TF_torch':>8} {'TF_tri':>7} {'eff_torch':>9} {'eff_tri':>8} {'spread%':>7}")
    sp = {"KN": [], "NK": []}
    for layout in ("KN", "NK"):
        for M, N, K, lab in SHAPES:
            def mk():
                a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.05
                if layout == "KN":
                    return a, torch.randn(K, N, device="cuda", dtype=torch.bfloat16) * 0.05
                return a, (torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.05).t()      # F.linear weight view
            ws = (M * K + K * N + M * N) * 2
            pool = make_pool(mk, ws, pool_mb=192, max_sets=8)
            r = bench({"torch": mm_torch, "triton": mm_triton}, pool, n=n, inner=2 if ws < (1 << 26) else 1, graph=True)
            t, g = r["torch"]["min_ms"] * 1e-3, r["triton"]["min_ms"] * 1e-3
            fl, by = 2 * M * N * K, (M * K + K * N + M * N) * 2
            eff = lambda s: max(fl / peak / 1e12, by / bw / 1e9) / s        # fraction of the roofline floor
            sp[layout].append(t / g)
            print(f"{layout:>6} {str((M, N, K)):>22} {ws/2**20:7.1f} {t*1e6:9.1f} {g*1e6:10.1f} {t/g:5.2f}x {fl/t/1e12:8.1f} {fl/g/1e12:7.1f} {eff(t):9.2f} {eff(g):8.2f} {r['triton']['spread_pct']:7.1f}")
    allv = sp["KN"] + sp["NK"]
    for k, v in sp.items():
        print(f"GEOMEAN_SPEEDUP_VS_TORCH_{k}={math.exp(sum(map(math.log, v))/len(v)):.4f}")
    print(f"GEOMEAN_SPEEDUP_VS_TORCH={math.exp(sum(map(math.log, allv))/len(allv)):.4f}")
