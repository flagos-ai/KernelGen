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
"""Reference implementation of kernelgen-mcp/references/gfx1201/benchmark-protocol.md.

- cache residency: inputs are rotated through a pool whose total size exceeds `pool_mb`
  (default 192 MB > 64 MB Infinity Cache), unless cache_mode="hot" (single copy).
- statistic: events around `inner` back-to-back launches of one candidate; candidates are
  interleaved (A B C A B C ...); report min and median over `n` samples.
- baseline health: efficiency vs a given peak.

Usage (library):
    from amd_bench import make_pool, bench
    pool = make_pool(lambda: (x, w), bytes_per_set)       # list of input tuples
    res = bench({"torch": f_torch, "triton": f_tri}, pool, n=200, inner=1)
    # f(*inputs) -> output; res[name] = {"min_ms","median_ms"}
"""
import faulthandler
import os
import statistics
import sys

import torch

# A graph that captures many launches over many distinct buffers hung on gfx1201 (two graphs, 256 launches each over 256 input tensors,
# reproduced with plain torch.cuda.CUDAGraph on two machines; see references/gfx1201/benchmark-protocol.md 2c and optimization_analysis/amd_gfx1201/RESULTS.md).
# 32 captured launches did not hang in the same experiment. The cap is applied here, whatever `inner` a script asks for.
MAX_GRAPH_LAUNCHES = int(os.environ.get("AMD_BENCH_MAX_GRAPH_LAUNCHES", "32"))
# Per-call watchdog: a hung kernel blocks torch.cuda.synchronize() forever. bench() arms faulthandler's timer (dumps the stack and exits
# with status 1); it OWNS that timer (a script's own faulthandler.dump_traceback_later is replaced while bench() runs). 0 disables.
WATCHDOG_S = float(os.environ.get("AMD_BENCH_WATCHDOG_S", "150"))
_warned = False


def make_pool(make_inputs, bytes_per_set, pool_mb=192, cache_mode="rotated", max_sets=64):
    """make_inputs() must return a fresh tuple of tensors each call."""
    if cache_mode == "hot":
        return [make_inputs()]
    k = max(2, min(max_sets, int(pool_mb * 2**20 // max(bytes_per_set, 1)) + 1))
    return [make_inputs() for _ in range(k)]


def _graphed(f, pool, inner):
    """Capture `inner` launches (rotating through the pool) into one HIP graph; returns a replay callable.
    Removes host launch cost, which is what a graph-mode deployment (and the warm-start data) excludes."""
    for i in range(3):
        f(*pool[i % len(pool)])
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(inner):
            f(*pool[i % len(pool)])
    return lambda *_: g.replay()


def bench(cands, pool, n=200, inner=1, warmup=20, graph=False, watchdog_s=None):
    """graph=True: each sample replays a graph of min(max(inner, min(len(pool), 32)), MAX_GRAPH_LAUNCHES) launches that cycles the pool
    (device time, no host cost). The cap (default 32) means a pool larger than 32 sets is cycled only 32 sets at a time per replay: working sets
    below ~2 MB per call can stay partly Infinity-Cache resident (they are launch bound anyway); sets of >= 6 MB still cycle >= 192 MB.
    A per-call watchdog (default 150 s, `watchdog_s` or env AMD_BENCH_WATCHDOG_S, 0 = off) kills a hung process with a stack dump."""
    wd = WATCHDOG_S if watchdog_s is None else watchdog_s
    if wd > 0:
        faulthandler.dump_traceback_later(wd, exit=True)
    try:
        return _bench(cands, pool, n, inner, warmup, graph)
    finally:
        if wd > 0:
            faulthandler.cancel_dump_traceback_later()


def _bench(cands, pool, n, inner, warmup, graph):
    global _warned
    names = list(cands)
    if graph:
        # Rotation happens between the launches captured in ONE graph, so capture enough launches to cycle the pool
        # (with inner=1 every replay would reuse pool[0] and small working sets would stay Infinity-Cache resident).
        want = max(inner, min(len(pool), 32))
        gi = min(want, MAX_GRAPH_LAUNCHES)
        if want > gi and not _warned:
            print(f"[amd_bench] graph capture capped at {gi} launches per graph (asked for {want}); see graph_hang_investigation_2026-12-07", file=sys.stderr, flush=True)
            _warned = True
        cands = {nm: _graphed(f, pool, gi) for nm, f in cands.items()}
        pool, inner_launch, inner = [()], 1, gi      # replay takes no args; time = whole graph / gi launches
    else:
        inner_launch = inner
    for nm in names:                       # warmup + compile
        for i in range(warmup):
            cands[nm](*pool[i % len(pool)])
    torch.cuda.synchronize()
    samples = {nm: [] for nm in names}
    ev = lambda: torch.cuda.Event(enable_timing=True)
    it = 0
    pend = []
    for s in range(n):
        for nm in names:                   # interleave
            a, b = ev(), ev()
            a.record()
            for _ in range(inner_launch):
                cands[nm](*pool[it % len(pool)])
                it += 1
            b.record()
            pend.append((nm, a, b))
    torch.cuda.synchronize()
    for nm, a, b in pend:
        samples[nm].append(a.elapsed_time(b) / inner)
    return {nm: {"min_ms": min(v), "median_ms": statistics.median(v),
                 "spread_pct": 100 * (statistics.median(v) - min(v)) / statistics.median(v)}
            for nm, v in samples.items()}


def fmt(res, base=None):
    out = []
    for nm, r in res.items():
        s = f"{nm:>14}: min {r['min_ms']*1e3:9.2f} us  median {r['median_ms']*1e3:9.2f} us"
        if base and nm != base:
            s += f"   speedup(min) {res[base]['min_ms']/r['min_ms']:.3f}x  (median {res[base]['median_ms']/r['median_ms']:.3f}x)"
        out.append(s)
    return "\n".join(out)
