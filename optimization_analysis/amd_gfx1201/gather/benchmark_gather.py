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

"""gather(last dim) benchmark following references/gfx1201/benchmark-protocol.md: rotated inputs, interleaved, graph-mode device time.
Strongest baseline = min(torch.gather, flat take: x.view(-1)[idx + row*V])."""
import math
import sys

import torch

from amd_bench import bench, make_pool
from gather_torch import gather_torch
from gather_triton import gather_triton

# (R, V, K, dtype); K == V means the dense case (idx is a per-row permutation)
SHAPES = [(1, 151936, 1, "bf16"), (1, 151936, 50, "bf16"), (8, 151936, 20, "bf16"), (64, 151936, 1, "bf16"), (64, 151936, 50, "bf16"), (64, 151936, 256, "bf16"),
          (256, 32000, 20, "bf16"), (33, 128256, 129, "bf16"), (1, 151936, 20, "fp32"), (64, 151936, 20, "fp32"),
          (8, 151936, 151936, "bf16"), (64, 32000, 32000, "fp32"), (2048, 4096, 4096, "bf16")]
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}


def f_take(x, idx):
    R, V = x.shape
    flat = idx + torch.arange(R, device=x.device, dtype=idx.dtype)[:, None] * V
    return x.reshape(-1)[flat]


def make_idx(R, V, K):
    if K == V:
        return torch.stack([torch.randperm(V, device="cuda") for _ in range(R)]) if R * V <= 4_000_000 else torch.argsort(torch.rand(R, V, device="cuda"), dim=-1)
    return torch.randint(0, V, (R, K), device="cuda")


def run_shapes(shapes, cands_extra=None, n=40, tag=""):
    logs = []
    for R, V, K, dt in shapes:
        d = DT[dt]
        el = torch.empty((), dtype=d).element_size()
        traffic = R * K * (el + 8 + el)                 # idx read (int64) + gathered element read + output write (random 64 B lines are not counted)
        ws = R * V * el + R * K * 8
        mk = lambda: (torch.randn(R, V, device="cuda", dtype=d), make_idx(R, V, K))
        pool = make_pool(mk, ws, max_sets=64 if K == V else 256)
        c = {"gather": gather_torch, "take": f_take, "triton": gather_triton}
        if cands_extra:
            c.update(cands_extra)
        x0, i0 = pool[0]
        y = gather_triton(x0, i0)
        assert y.shape == (R, K) and y.dtype == d and torch.equal(y, torch.gather(x0, -1, i0)), "candidate failed oracle"
        r = bench(c, pool, n=n, inner=min(len(pool), 64), graph=True)
        base = min(r["gather"]["min_ms"], r["take"]["min_ms"])
        g = r["triton"]["min_ms"]
        logs.append(base / g)
        noisy = max(v["spread_pct"] for v in r.values()) > 10
        extra = "".join(f" {k}={v['min_ms']*1e3:.2f}" for k, v in r.items() if k not in ("gather", "take", "triton"))
        print(f"{tag}{str((R, V, K)):>22} {dt} ws={ws/2**20:7.2f}MB pool={len(pool)*ws/2**20:6.0f}MB gather={r['gather']['min_ms']*1e3:8.2f} take={r['take']['min_ms']*1e3:8.2f}"
              f" triton={g*1e3:8.2f} us  spd_strongest={base/g:5.2f}x spread={r['triton']['spread_pct']:4.1f}%{' NOISY' if noisy else ''}{extra}", flush=True)
    return logs


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    print(f"# arch={arch} bus={torch.cuda.get_device_properties(0).pci_bus_id} torch={torch.__version__} mode=graph(device time) cache_mode=rotated(pool>=192MB where the set cap allows) stat=min over {n} samples, interleaved")
    logs = run_shapes(SHAPES, n=n)
    print(f"GEOMEAN_SPEEDUP_VS_STRONGEST={math.exp(sum(math.log(v) for v in logs)/len(logs)):.4f}")
