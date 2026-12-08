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

"""index_select(dim 0) benchmark following references/gfx1201/benchmark-protocol.md: one big table (>> Infinity Cache, random rows are cold), rotated random index sets,
interleaved, graph-mode device time. Strongest baseline = min(torch.index_select, F.embedding, table[idx])."""
import math
import sys

import torch
import torch.nn.functional as F

from amd_bench import bench
from index_select_torch import index_select_torch
from index_select_triton import index_select_triton

# (V, D, n) bf16 unless noted
SHAPES = [(151936, 4096, 1, "bf16"), (151936, 4096, 8, "bf16"), (151936, 4096, 64, "bf16"), (151936, 4096, 512, "bf16"), (151936, 4096, 2048, "bf16"), (151936, 4096, 8192, "bf16"),
          (32000, 2048, 1, "bf16"), (32000, 2048, 256, "bf16"), (32000, 2048, 8192, "bf16"),
          (128256, 5120, 64, "bf16"), (151936, 2880, 1024, "bf16"), (65536, 1024, 8192, "bf16"),
          (32000, 4096, 256, "fp32")]
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}
_TABLES = {}


def table_for(V, D, dt):
    key = (V, D, dt)
    if key not in _TABLES:
        _TABLES.clear()
        torch.cuda.empty_cache()
        _TABLES[key] = torch.randn(V, D, device="cuda", dtype=DT[dt])
    return _TABLES[key]


def f_embedding(t, i):
    return F.embedding(i, t)


def f_index(t, i):
    return t[i]


def run_shapes(shapes, cands_extra=None, n=40, tag=""):
    logs = []
    for V, D, nidx, dt in shapes:
        t = table_for(V, D, dt)
        el = t.element_size()
        traffic = 2 * nidx * D * el + nidx * 8
        n_sets = max(4, min(256, int(192 * 2**20 // max(traffic, 1)) + 1))
        pool = [(t, torch.randint(0, V, (nidx,), device="cuda")) for _ in range(n_sets)]
        c = {"index_select": lambda tt, ii: index_select_torch(tt, 0, ii), "embedding": f_embedding, "index": f_index,
             "triton": lambda tt, ii: index_select_triton(tt, 0, ii)}
        if cands_extra:
            c.update(cands_extra)
        y = index_select_triton(t, 0, pool[0][1])
        assert y.shape == (nidx, D) and y.dtype == t.dtype and torch.equal(y, t[pool[0][1]]), "candidate failed oracle"
        r = bench(c, pool, n=n, inner=min(len(pool), 64), graph=True)
        base = min(r["index_select"]["min_ms"], r["embedding"]["min_ms"], r["index"]["min_ms"])
        g = r["triton"]["min_ms"]
        logs.append(base / g)
        noisy = max(v["spread_pct"] for v in r.values()) > 10
        extra = "".join(f" {k}={v['min_ms']*1e3:.2f}" for k, v in r.items() if k not in ("index_select", "embedding", "index", "triton"))
        print(f"{tag}{str((V, D, nidx)):>22} {dt} traffic={traffic/2**20:7.2f}MB sets={n_sets:3d} index_select={r['index_select']['min_ms']*1e3:8.2f} embedding={r['embedding']['min_ms']*1e3:8.2f} index={r['index']['min_ms']*1e3:8.2f}"
              f" triton={g*1e3:8.2f} us  spd_strongest={base/g:5.2f}x GB/s={traffic/(g*1e-3)/1e9:5.0f} spread={r['triton']['spread_pct']:4.1f}%{' NOISY' if noisy else ''}{extra}", flush=True)
    return logs


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    print(f"# arch={arch} bus={torch.cuda.get_device_properties(0).pci_bus_id} torch={torch.__version__} mode=graph(device time) cache_mode=cold random rows of a >=0.13 GB table, index sets rotated stat=min over {n} samples, interleaved")
    logs = run_shapes(SHAPES, n=n)
    print(f"GEOMEAN_SPEEDUP_VS_STRONGEST={math.exp(sum(math.log(v) for v in logs)/len(logs)):.4f}")
