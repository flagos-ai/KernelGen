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

"""argmax(last dim) benchmark following references/gfx1201/benchmark-protocol.md: rotated inputs, interleaved, graph-mode device time.
Strongest baseline per shape = min(torch.argmax, torch.max(x,-1).indices). FlagGems argmax (if importable) is a comparison column only."""
import math
import sys

import torch

from amd_bench import bench, make_pool
from argmax_torch import argmax_torch
from argmax_triton import argmax_triton

import os
try:
    if not os.environ.get('GEMS'): raise ImportError('FlagGems column is opt-in (GEMS=1): a run with it in the default list did not finish in 10 min, cause not determined')
    import gems_import; gems_import.load()
    from flag_gems.ops.argmax import argmax as _gems
    gems = lambda x: _gems(x, dim=-1)
except Exception:  # noqa
    gems = None

# (rows, vocab, dtype)
SHAPES = [(1, 32000, "bf16"), (1, 151936, "bf16"), (8, 128256, "bf16"), (64, 32000, "bf16"), (64, 151936, "bf16"),
          (33, 152000, "bf16"), (256, 8192, "bf16"), (4, 1048576, "bf16"),
          (1, 128256, "fp32"), (8, 151936, "fp32"), (64, 151936, "fp32")]
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}


def torch_max_idx(x):
    return torch.max(x, dim=-1).indices


def run_shapes(shapes, cands_extra=None, n=60, tag=""):
    logs = []
    rows = []
    for M, N, dt in shapes:
        d = DT[dt]
        mk = lambda: (torch.randn(M, N, device="cuda", dtype=d),)
        ws = M * N * torch.empty((), dtype=d).element_size()
        pool = make_pool(mk, ws, max_sets=256)
        c = {"argmax": argmax_torch, "max_idx": torch_max_idx, "triton": argmax_triton}
        if gems is not None:
            c["gems"] = gems
        if cands_extra:
            c.update(cands_extra)
        x0 = pool[0][0]
        y = argmax_triton(x0)
        assert y.dtype == torch.int64 and y.shape == (M,) and torch.equal(x0.gather(-1, y[:, None]), x0.amax(-1, keepdim=True))
        r = bench(c, pool, n=n, inner=min(len(pool), 64 if gems is not None else 256), graph=True)
        base = min(r["argmax"]["min_ms"], r["max_idx"]["min_ms"])
        g = r["triton"]["min_ms"]
        logs.append(base / g)
        noisy = max(v["spread_pct"] for v in r.values()) > 10
        rows.append((M, N, dt, ws, len(pool), r, base, g, noisy))
        extra = "".join(f" {k}={v['min_ms']*1e3:.2f}" for k, v in r.items() if k not in ("argmax", "max_idx", "triton", "gems"))
        print(f"{tag}{str((M, N)):>16} {dt} ws={ws/2**20:7.2f}MB pool={len(pool)*ws/2**20:6.0f}MB argmax={r['argmax']['min_ms']*1e3:8.2f} max_idx={r['max_idx']['min_ms']*1e3:8.2f}"
              f" gems={(r['gems']['min_ms']*1e3 if 'gems' in r else float('nan')):8.2f} triton={g*1e3:8.2f} us  spd_strongest={base/g:5.2f}x GB/s={ws/(g*1e-3)/1e9:5.0f} spread={r['triton']['spread_pct']:4.1f}%{' NOISY' if noisy else ''}{extra}", flush=True)
    return logs


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    print(f"# arch={arch} bus={torch.cuda.get_device_properties(0).pci_bus_id} torch={torch.__version__} mode=graph(device time) cache_mode=rotated(pool>=192MB where the 256-set cap allows) stat=min over {n} samples, interleaved")
    logs = run_shapes(SHAPES, n=n)
    print(f"GEOMEAN_SPEEDUP_VS_STRONGEST={math.exp(sum(math.log(v) for v in logs)/len(logs)):.4f}")
