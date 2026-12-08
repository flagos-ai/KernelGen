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

"""attention-decode benchmark following references/gfx1201/benchmark-protocol.md (R9700): rotated inputs, interleaved, graph-mode device time,
two baselines (SDPA = contract; grouped bmm), speedup vs the STRONGEST (faster) baseline, roofline efficiency vs the measured read ceiling."""
import math
import sys

import torch
import torch.nn.functional as F

from amd_bench import bench, make_pool
from attn_torch import attn_torch
from attn_triton import attn_triton

SHAPES = [(1, 32, 8, 2048, 128), (1, 32, 8, 16384, 128), (8, 32, 8, 4096, 128), (32, 32, 8, 2048, 128), (8, 32, 8, 16384, 128), (16, 64, 8, 4096, 64)]


def attn_bmm(q, k, v):                    # grouped bmm baseline: one [G, D] x [D, S] product per (batch, kv head)
    B, Hq, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    s = torch.matmul(q.view(B, Hkv, G, D), k.transpose(-1, -2)) * (1.0 / math.sqrt(D))
    return torch.matmul(torch.softmax(s.float(), dim=-1).to(q.dtype), v).reshape(B, Hq, D)


def read_ceiling():
    n = 512 * 2**20 // 2
    p = make_pool(lambda: (torch.empty(n, device="cuda", dtype=torch.bfloat16).normal_(),), n * 2, pool_mb=400)
    return n * 2 / (bench({"s": lambda a: a.sum()}, p, n=20)["s"]["min_ms"] * 1e-3) / 1e9


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    bw = read_ceiling()
    print(f"# arch={arch} torch={torch.__version__} mode=graph(device time) cache_mode=rotated stat=min over {n} samples interleaved; measured read ceiling {bw:.0f} GB/s")
    print(f"{'shape':>26} {'KV_MB':>7} {'sdpa_us':>8} {'bmm_us':>8} {'triton_us':>9} {'spd_sdpa':>8} {'spd_best':>8} {'GB/s_tri':>8} {'eff_tri':>7} {'eff_best':>8} {'spread%':>7}")
    sp = []
    for B, Hq, Hkv, S, D in SHAPES:
        def mk():
            return (torch.randn(B, Hq, D, device="cuda", dtype=torch.bfloat16),
                    torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.bfloat16), torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.bfloat16))
        kv = 2 * B * Hkv * S * D * 2
        pool = make_pool(mk, kv + B * Hq * D * 4, max_sets=6)
        a = pool[0]
        r0 = (attn_triton(*a).float() - attn_torch(*a).float()).abs().max()
        assert r0 < 0.15, r0
        r = bench({"sdpa": attn_torch, "bmm": attn_bmm, "triton": attn_triton}, pool, n=n, inner=1, graph=True)
        s, b, g = (r[k]["min_ms"] * 1e-3 for k in ("sdpa", "bmm", "triton"))
        best = min(s, b)
        sp.append(best / g)
        print(f"{str((B, Hq, Hkv, S, D)):>26} {kv/2**20:7.1f} {s*1e6:8.1f} {b*1e6:8.1f} {g*1e6:9.1f} {s/g:7.2f}x {best/g:7.2f}x {kv/g/1e9:8.0f} {kv/g/1e9/bw:7.2f} {kv/best/1e9/bw:8.2f} {r['triton']['spread_pct']:7.1f}")
    print(f"GEOMEAN_SPEEDUP_VS_BEST_BASELINE={math.exp(sum(map(math.log, sp))/len(sp)):.4f}")
