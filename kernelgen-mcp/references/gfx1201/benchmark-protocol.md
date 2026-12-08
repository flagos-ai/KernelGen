<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# Benchmark protocol for gfx1201 (and other Radeon parts)

Purpose: the speedup that KernelGen reports must survive re-measurement. Every rule below corresponds to a case in `amd_radeon_kernels` where the first measurement was wrong (`diagnostic_cases.md`, `known_issues.md`, `docs/benchmarking.md`).

## 1. Cache residency (Infinity Cache ~64 MB on R9700)

- Compute the **working set** per call: bytes of all inputs + outputs that are re-read across calls (weights especially).
- If `working_set < 64 MB`: the timing is IC-resident. Either (a) rotate through `ceil(128 MB / working_set) + 1` distinct input copies per timed iteration, or (b) flush with a >= 256 MB write between launches, or (c) state explicitly that the deployment is IC-resident and report both numbers (`cold` and `hot`).
- Never compare candidates that hold different numbers of weight copies. (Case 1b: two copies = 96 MB > IC flipped the verdict; with one copy, 18/18 merged-GEMM shapes won.)
- Any reported bandwidth above the **measured** ceiling on that box (copy / read-only kernels over > 256 MB, §6b; 552 GB/s in the source repo, 572-628 GB/s measured on ROCm 7.2.4) means the data was cache-resident, not that the kernel is fast.

## 2. Statistic and noise

- The noise floor on R9700 is about +-2% (+-5% across boosted runs). Differences below 3% are a tie; say so, do not rank.
- Use many **single-launch** timings (events around one launch, `>= 200` launches after warmup) and report `min` and `median`; interleave candidates (A B A B ...) rather than timing all of A then all of B. Batch-average timing hid effects and several "neutral" ablations later reversed (case 8).
- Warmup: at least 10 launches **and** until the autotuner has settled; boost clocks take several runs to settle, so repeat the whole measurement >= 3 times and take the median of medians.
- Include host cost if the deployment runs eagerly; exclude it (graph replay) if the deployment uses a HIP graph. Report which.
- **Measurement mode must match when comparing with warm-start data.** The warm-start `reason` strings say `(graph)` or `(cold)`. Triton's Python launch cost is a property of the **host CPU**, not the GPU: the same rms_norm decode row measured 16.9 us eager / 3.1 us graph on the R9700 host, but 6.1 us eager / 3.5 us graph on the W7900 host (same container image, same Triton build). Always measure launch overhead on the machine you report from; do not carry a number between hosts (the R9700-host warm-start row says 2.5 us in graph mode). Comparing an eager number with a graph-mode row would have made the kernel look 3-7x too slow.
- **Absolute numbers drift across runs (~10%).** The same `F.rms_norm` [8192,4096] measured 208 us in one run and 229 us in another (different mode, boost clocks). Only A/B pairs measured in the same run, interleaved, are comparable; do not compare a number from today with one from another run, another toolchain, or the warm-start table, except as a ratio.

## 3. Sustained vs burst (W7900 only)

- W7900: same kernel 1.0 ms with >= 2 ms idle between launches vs 1.4-1.5 ms back-to-back. Report both: `burst` (gap >= 2 ms, min) and `sustained` (back-to-back, median).
- R9700 shows no such effect (+-5%). Run long sweeps in slices (10 min work, 5 min rest) on W7900: it lost the GPU 6 times after 14-25 min of continuous load (`known_issues.md`).

## 4. Baseline health check (do this before computing any speedup)

A baseline can itself be pathological. On gfx1201, hipBLASLt (via `torch.matmul`) picks a bad solution for some shapes on ROCm 7.14 / 10.1 (not on ROCm 7.2.4): M=2048, N=4096, K=14336 took 31 ms vs ~2.5 ms. The affected shapes follow no simple rule.

For GEMM-like baselines:
1. `flops = 2*M*N*K`; `eff = flops / t_baseline / peak`. Use the measured peak of the card (not the datasheet): for bf16 on R9700 the tuned kernels reach ~87-125 TFLOP/s on large shapes, so a baseline below ~35% of the card's observed peak on a large compute-bound shape (M >= 256, >= 4 GFLOP) is **suspect**.
2. If suspect: time a second reference (a different layout, e.g. `a @ b.T.contiguous().T`, or the Triton GEMM) and, if it is >= 1.5x faster, mark the baseline **unhealthy**. Report the speedup against both the stock baseline and the healthier one; claims for the paper / PR use the healthier one.
3. For memory-bound baselines: `bytes / t` vs 552 GB/s; far below (< 35%) at a large size is suspect.
4. Record the ROCm and torch versions next to every baseline number.
5. **Pick the strongest baseline, report the straw man separately.** For rms_norm the PyTorch eager composite (`x.float().pow(2).mean ...`) is 10x slower than `torch.nn.functional.rms_norm`; a Triton kernel is 10x faster than the first and 0.9-1.0x of the second on prefill shapes. Always include the fused PyTorch API when one exists and quote the speedup against it.
6. Validated on ROCm 7.2.4 / torch 2.10 / R9700 (2026-12-07): `torch.matmul` was **not** pathological there (M=2048,N=4096,K=14336: 1.71 ms = 140 TFLOP/s; M=8192,N=2880,K=4096: 1.47 ms = 132 TFLOP/s), consistent with the 7.14 / 10.1-only finding. The check passes on 7.2.4; keep it, because other ROCm versions are affected.

## 5. Autotune and compile guards

- Wrap every autotune config's first compile in a timeout (suggested 60 s; healthy configs compile in ~0.3 s). A config that exceeds it is dropped and logged, not retried. One config of 57 hung the Triton AMD backend forever on gfx1100.
- Do the sweep in a subprocess per config (or kill the process on timeout); a hung compile leaves the GPU idle and the process spinning.
- Autotune search dimensions that mattered on gfx1201: tile (BM, BN, BK), `num_warps`, `num_stages`, K-stagger `KSTG`, pitch padding. Use measured winners from `warmstart/` as seeds, not as constraints.

## 6. Correctness oracle used by the benchmark

- Reference must be independent of the candidate: an fp32 computation on the same inputs, not the same wrapper, and not a MIOpen op on R9700 containers (NaN / hang seen).
- `assert_close` alone is not enough (7 of 9 malformed outputs passed in a test of it). Also check: output shape and dtype equal, `isfinite` all, `+inf` vs `-inf` mismatch, and a case with an input containing NaN/inf if the op's semantics define it.
- Check the **new kernel was actually used** (a dispatcher fallback silently returns the baseline result): assert on a counter, a kernel-name in the profiler trace, or a different timing signature.

## 2c. Graph-capture limits and watchdog (hang found 2026-12-07)
A pair of graphs (a Triton two-launch argmax and `torch.argmax`), each capturing **256** launches over a pool of **256** distinct input tensors, hung at `graph.replay()` / `torch.cuda.synchronize()` on gfx1201, reproduced with plain `torch.cuda.CUDAGraph` (no harness) on one of two machines; 32 captured launches, one input buffer, eager interleaving, or either kernel alone did not hang. Root cause unknown (`optimization_analysis/amd_gfx1201/RESULTS.md` (section on the graph-capture hang)). Rules:
- capture **at most 32 launches per graph** (`scripts/amd_bench.py` caps it, `AMD_BENCH_MAX_GRAPH_LAUNCHES`); the consequence is that a pool bigger than 32 sets is cycled 32 sets at a time: per-call working sets below ~2 MB can stay partly Infinity-Cache resident (they are launch bound anyway), sets of >= 6 MB still cycle >= 192 MB;
- every graph-mode benchmark runs under a watchdog (`bench()` arms faulthandler for 150 s per call, `AMD_BENCH_WATCHDOG_S`) **and** an outer `timeout -s KILL`; after a hang check the card (`rocm-smi --showuse --showtemp`) before the next run, and never reproduce a hang on a shared card repeatedly;
- do not ship a kernel whose only evidence is graph-captured benchmarks of many launches without an eager soak run; a kernel that "hangs only in the paired harness" is a defect until explained.

## 6b. Roofline constants: measure, do not assume

The ~552 GB/s read ceiling quoted in the source repo did not hold on the validation box (ROCm 7.2.4): a copy kernel reached 572-592 GB/s (read+write), a read-only `sum` 610-628 GB/s, and `F.rms_norm` [8192,4096] (128 MB traffic) ran at ~620-645 GB/s. A roofline floor computed with 552 GB/s would have been *above* the measured time. In Step 3.0 measure `copy_` and `sum` bandwidth on the running box with a working set > 256 MB and use the larger of the two as the memory ceiling; for compute use the best of torch.matmul at a large square shape (R9700 bf16: ~130-140 TFLOP/s on this box). Shapes whose per-call traffic is under ~64 MB are IC- or launch-bound; a bandwidth roofline does not apply to them.

## 7. What to record per measurement

`{arch, device, rocm, torch, triton, op, shape, dtype, working_set_MB, cache_mode (cold|hot|rotated), stat (min|median), n_launches, gap_ms, gpu_clock/temp if available, baseline_health (ok|suspect|unhealthy), t_baseline_ms, t_candidate_ms, speedup, noise_floor_pct}`.

## 8. Shared machines

Other containers may use the GPU. Before timing: `rocm-smi --showuse` (or `rocm-smi`) and abort or warn if another process is using the target GPU; GEAK serialises GPU access with `flock` (its `gpu_lock.sh`). A suggested lock: `flock /tmp/gpu0.lock <command>`.

## 2d. Update 2026-12-08: the graph hang is not specific to our kernels
On .103 (HIP 2): two graphs of 256 captured launches over 256 distinct input tensors, replayed alternately. The skill's two-launch argmax + torch.argmax passed (0.22 s) in the plain repro (G1) and with torch sum (G2), but a **trivial one-launch Triton kernel + torch.argmax hung** (G3, 75 s watchdog at `graph.replay`; the card recovered within a minute, use 67% right after the kill, 0% later). So the trigger is the capture pattern (many launches/buffers, with Triton launches and torch.argmax in the graphs), not a specific kernel algorithm, and the hang is non-deterministic across kernels. The 32-launch cap stays. Remaining ladder (G4-G9: Triton+sum, torch-only, thresholds) not yet run; see graph_hang_investigation_2026-12-07.
