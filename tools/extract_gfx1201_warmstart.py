#!/usr/bin/env python3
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
"""Build the gfx1201 warm-start table from amd_radeon_kernels device profiles.

Input : <amd_radeon_kernels>/profiles/gfx1201/*.json  (offline benchmark results, no kernel code)
Output: kernelgen-mcp/references/gfx1201/warmstart/warmstart.json  and  SUMMARY.md

Only `buckets` that carry a `measured` {impl: ms} map are used.  `entries` tables
(conv3d, dense_gemv_fp8_g32, ...) are per-kernel tuning parameters, not
implementation comparisons, and are skipped.

For each (operator, shape) the table records the best implementation, the best
Triton implementation (if one was measured) and triton_over_best = t_triton / t_best.
That ratio is the useful number for KernelGen: ~1.0 means Triton is already at the
measured ceiling for that shape (stop early); >> 1 means a non-Triton path (HIP /
hipBLASLt) is much faster and the Triton kernel has headroom or a hard limit.

Usage: python tools/extract_gfx1201_warmstart.py /home/work/amd_radeon_kernels
"""
import glob, json, os, subprocess, sys

def main(src, out):
    prof = os.path.join(src, "profiles", "gfx1201")
    try:
        commit = subprocess.check_output(["git", "-c", "safe.directory=*", "-C", src, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    ops, skipped = {}, []
    for f in sorted(glob.glob(os.path.join(prof, "*.json"))):
        d = json.load(open(f))
        op = d.get("operator", os.path.basename(f)[:-5])
        meta = d.get("meta") or {}
        rows = []
        for b in d.get("buckets", []):
            m = b.get("measured")
            if not m:
                continue
            best_impl, best_t = min(m.items(), key=lambda kv: kv[1])
            tri = {k: v for k, v in m.items() if k.startswith("triton/")}
            ref = {k: v for k, v in m.items() if k.startswith("reference/")}
            r = {
                "shape": b["match"].get("shape"),
                "dtype": b["match"].get("dtype"),
                "quantization": b["match"].get("quantization"),
                "label": b.get("label"),
                "best_impl": best_impl, "best_ms": best_t,
                "chosen_impl": b.get("impl"),
            }
            if tri:
                ti, tt = min(tri.items(), key=lambda kv: kv[1])
                r.update(triton_impl=ti, triton_ms=tt, triton_over_best=round(tt / best_t, 3))
            if ref:
                ri, rt = min(ref.items(), key=lambda kv: kv[1])
                r.update(reference_ms=rt, best_over_reference=round(best_t / rt, 3))
            rows.append(r)
        if rows:
            ops[op] = {"toolchain": meta.get("toolchain"), "measured": meta.get("measured"),
                       "stat": "cold/graph per reason string; see source profile", "rows": rows}
        else:
            skipped.append(op)
    doc = {"arch": "gfx1201", "device": "AMD Radeon AI PRO R9700", "source": "amd_radeon_kernels/profiles/gfx1201",
           "source_commit": commit, "ops": ops, "skipped_tuning_tables": skipped,
           "caveat": "Timings are ms on the toolchain in each op's `toolchain` field (ROCm 7.14 / torch 2.14); "
                     "on other ROCm versions treat as stale and re-measure the baseline."}
    os.makedirs(out, exist_ok=True)
    json.dump(doc, open(os.path.join(out, "warmstart.json"), "w"), indent=1)

    L = ["# gfx1201 warm-start summary (generated, do not edit)", "",
         f"Source: amd_radeon_kernels @ {commit}, R9700, toolchain per op (ROCm 7.14 / torch 2.14).", "",
         "`tri/best` = best measured Triton time / best measured time of any implementation (1.00 = Triton is the best).", "",
         "| operator | shapes | Triton measured | Triton best in | median tri/best | max tri/best | best impl family |", "|---|---|---|---|---|---|---|"]
    for op, v in ops.items():
        rows = v["rows"]; tr = [r for r in rows if "triton_over_best" in r]
        rat = sorted(r["triton_over_best"] for r in tr)
        win = sum(1 for r in tr if r["triton_over_best"] <= 1.0001)
        fam = sorted({r["best_impl"].split("/")[0] + "/" + r["best_impl"].split("/")[1] for r in rows})
        L.append(f"| {op} | {len(rows)} | {len(tr)} | {win} | {rat[len(rat)//2] if rat else '-'} | {rat[-1] if rat else '-'} | {', '.join(fam)} |")
    L += ["", f"Skipped (tuning-parameter tables, no implementation comparison): {', '.join(skipped)}", ""]
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(L))
    print("ops:", len(ops), "skipped:", skipped)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/work/amd_radeon_kernels",
         os.path.join(here, "..", "kernelgen-mcp", "knowledge", "gfx1201", "warmstart"))
