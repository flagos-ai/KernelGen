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

"""cumsum(last dim) benchmark following references/gfx1201/benchmark-protocol.md: rotated inputs, interleaved, graph-mode device time.
Strongest baseline = torch.cumsum. FlagGems cumsum (comparison column, if importable)."""
import math
import sys

import torch

from amd_bench import bench, make_pool
from cumsum_torch import cumsum_torch
from cumsum_triton import cumsum_triton

import os
try:
    if not os.environ.get('GEMS'): raise ImportError('FlagGems column is opt-in (GEMS=1): a run with it in the default list did not finish in 10 min, cause not determined')
    import gems_import; gems_import.load()
    from flag_gems.ops.cumsum import cumsum as _gems
    gems = lambda x: _gems(x, dim=-1)
except Exception:  # noqa
    gems = None

SHAPES = [(1, 32000, "bf16"), (1, 151936, "bf16"), (8, 128256, "bf16"), (64, 32000, "bf16"), (64, 151936, "bf16"),
          (33, 152000, "bf16"), (256, 8192, "bf16"), (4, 1048576, "bf16"), (1, 4194304, "bf16"),
          (1, 128256, "fp32"), (8, 151936, "fp32"), (64, 151936, "fp32"), (1, 1048576, "fp32")]
LOGS_ACC = []
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}


def ref_check(x, y):
    xd = x[:1].double()
    ref = xd.cumsum(-1)
    cabs = xd.abs().cumsum(-1)
    rt, at = (2.0 ** -8, 2e-6) if x.dtype == torch.bfloat16 else (1e-6, 2e-6)
    return bool(((y[:1].double() - ref).abs() <= rt * ref.abs() + at * cabs + 1e-30).all())


def torch_f32(x):          # accurate bf16 baseline: fp32 scan, cast back (torch.cumsum on bf16 is NOT accurate on this build, see probe_torch_oracle.txt)
    return torch.cumsum(x.float(), dim=-1).to(x.dtype)


def run_shapes(shapes, cands_extra=None, n=40, tag=""):
    logs = []
    logs_acc = []
    for M, N, dt in shapes:
        d = DT[dt]
        el = torch.empty((), dtype=d).element_size()
        ws = 2 * M * N * el        # read + write
        mk = lambda: (torch.randn(M, N, device="cuda", dtype=d) if dt == "fp32" else torch.rand(M, N, device="cuda", dtype=d),)
        pool = make_pool(mk, ws, max_sets=256)
        c = {"torch": cumsum_torch, "triton": cumsum_triton}
        if dt == "bf16":
            c["torch_f32"] = torch_f32
        if gems is not None:
            c["gems"] = gems
        if cands_extra:
            c.update(cands_extra)
        x0 = pool[0][0]
        y = cumsum_triton(x0)
        assert y.dtype == d and y.shape == x0.shape and ref_check(x0, y), "candidate failed fp64 oracle"
        r = bench(c, pool, n=n, inner=min(len(pool), 64 if gems is not None else 128), graph=True)
        base, g = r["torch"]["min_ms"], r["triton"]["min_ms"]
        logs.append(base / g)
        acc = r["torch_f32"]["min_ms"] if "torch_f32" in r else base
        logs_acc.append(acc / g)
        tor_ok = ref_check(x0, cumsum_torch(x0))
        noisy = max(v["spread_pct"] for v in r.values()) > 10
        extra = "".join(f" {k}={v['min_ms']*1e3:.2f}" for k, v in r.items() if k not in ("torch", "torch_f32", "triton", "gems"))
        print(f"{tag}{str((M, N)):>16} {dt} traffic={ws/2**20:7.2f}MB pool={len(pool)*ws/2**20:6.0f}MB torch={base*1e3:8.2f}(oracle {'ok' if tor_ok else 'FAIL'}) torch_f32={acc*1e3:8.2f} gems={(r['gems']['min_ms']*1e3 if 'gems' in r else float('nan')):8.2f} triton={g*1e3:8.2f} us"
              f"  spd_vs_torch={base/g:5.2f}x spd_vs_accurate={acc/g:5.2f}x GB/s={ws/(g*1e-3)/1e9:5.0f} spread={r['triton']['spread_pct']:4.1f}%{' NOISY' if noisy else ''}{extra}", flush=True)
    LOGS_ACC[:] = logs_acc
    return logs


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    print(f"# arch={arch} bus={torch.cuda.get_device_properties(0).pci_bus_id} torch={torch.__version__} mode=graph(device time) cache_mode=rotated(pool>=192MB where the 256-set cap allows) stat=min over {n} samples, interleaved")
    logs = run_shapes(SHAPES, n=n)
    print(f"GEOMEAN_SPEEDUP_VS_STRONGEST={math.exp(sum(math.log(v) for v in logs)/len(logs)):.4f}")
    print(f"GEOMEAN_SPEEDUP_VS_ACCURATE={math.exp(sum(math.log(v) for v in LOGS_ACC)/len(LOGS_ACC)):.4f}")
