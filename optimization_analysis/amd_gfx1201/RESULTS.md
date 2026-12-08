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

# Results of the gfx1201 work: nine operators, with and without the skill (2026-12-07 .. 2026-12-08)

Runnable material for every row (starting kernel, delivered kernel, oracle, tests, benchmark) is in the sub-directory of each operator, see `README.md`. Raw logs of the experiments are not part of the repository; the numbers below are the evidence the rules in `kernelgen-mcp/references/gfx1201/` were derived from.

## Setup
AMD Radeon AI PRO R9700 (gfx1201), ROCm 7.2.4, torch 2.10, FlagTree (Triton 3.6); idle cards of a shared box, ECC off; graph-mode device time (`kernelgen-mcp/scripts/amd_bench.py`, captured graphs capped at 32 launches, watchdog), rotated inputs (> 192 MB), candidates interleaved in ONE process, strongest PyTorch baseline (F.softmax, F.rms_norm, F.layer_norm, best of SDPA / grouped bmm, torch.mm, torch.argmax, torch.cumsum, best of torch.index_select / F.embedding / indexing, best of torch.gather / flat take). A row counts only if its spread (median vs min) is <= 10 %. Held-out = shapes not used to derive the rule; "unseen" = never swept.

## Results (geomean of baseline time / kernel time; primary shapes / held-out shapes)
| operator | naive start | **with skill** | control: median of 3 | control: best of 3 |
|---|---|---|---|---|
| softmax | 0.54 / 0.71 | **1.50 / 1.80** | 1.30 / 1.50 | 1.31 / 1.57 |
| layer_norm (bench / held-out) | 1.22 / 1.23 | 1.21 / **1.42** | 1.22 / 1.25 | 1.22 / 1.26 |
| layer_norm (fresh / mid shapes) | 0.85 / 1.20 | **1.29 / 1.75** | 1.12 / 1.24 | 1.13 / 1.50 |
| rms_norm | 1.22 / 1.25 | 1.24 / **1.38** | 1.23 / 1.29 | 1.24 / 1.36 |
| attention decode (primary / held-out / unseen) | 0.88 / 0.76 / 0.69 | **1.80 / 2.24 / 2.21** | 1.74 / 2.19 / 2.12 | 1.75 / 2.21 / 2.13 |
| mm, row-major weight | 0.58 / 0.65 | **0.94 / 0.89** | 0.88 / 0.82 | 0.90 / 0.83 |
| mm, transposed weight | 0.73 / 0.77 | **1.25 / 1.17** | 1.16 / 1.12 | 1.16 / 1.14 |
| argmax | 0.55 / 0.43 | **3.56 / 2.83** | 2.90 / 2.45 | 2.93 / 2.53 |
| cumsum (vs torch.cumsum) | 0.54 / 1.36 | **3.78 / 7.30** | 3.02 / 5.90 | 3.04 / 5.97 |
| index_select | 1.03 / 0.98 | **1.19 / 1.01** | 1.14 / 0.95 | 1.16 / 0.97 |
| gather | 1.06 / 0.87 | **1.12 / 1.09** | 1.01 / 1.01 | 1.09 / 1.11 |

Not clearly ahead: layer_norm bench set (tie, within 1 %), gather held-out (within noise of the best control), index_select and rms_norm (a few percent; both are bandwidth bound). Many raw ratios against the framework baseline are inflated where the baseline itself is slow (torch.argmax on long rows, torch.cumsum in bf16 on many rows, F.* kernels on the wave-capacity cliff): see `kernelgen-mcp/references/gfx1201/benchmark-protocol.md` section 4; only 5 of 18 argmax rows have a healthy baseline (geomean 1.24x there for the first shipped version).

## Control group
Control = a plain agent of the same model family, **without** the skill or this knowledge base, given the same naive kernel, the original tests and benchmark and the timing helper, a budget of about six attempts, and told not to read earlier results. Three independent runs per operator (27 kernels). All control kernels were run through the skill's extended test suites; two control kernels fail a launch-name check of the test (not a correctness failure) and one argmax control kernel fails the degenerate-row test (an all `-inf` row returns an out-of-range index); all were benchmarked on normal data.
Caveats: same model family, deliberately naive starting kernels, the knowledge base was built on these same operators (so "with skill" is not a blind result), three runs per operator is a small sample (the control runs differ by 3-15 % among themselves), MCP `optimize_kernel` was not used as a control (the server has no AMD backend), one card per comparison.

## What the experiments changed in the skill
1. **Do not ship a conservative fallback because of an unexplained hang.** argmax shipped a config-only kernel because a harness hang was not understood; a control agent that wrote the two-launch split-row kernel beat it (2.85 vs 2.11). Separate "the candidate hangs" from "my harness hangs" first.
2. **Atomic / spin-wait kernels are shipped only guarded.** Workspace per (device, stream) in eager mode, per captured launch (slots pre-allocated outside capture) under CUDA-graph capture, a stateless fallback, a forward-progress argument, a kill switch (`KERNELGEN_DISABLE_SPIN_KERNELS=1`), and forced-overlap concurrency tests (long kernels on >= 4 streams, two graphs on two streams, eager + graph). Gain over the previously shipped unguarded-free versions on the benchmark sets of that experiment: argmax 3.01 -> 3.57, cumsum 3.06 -> 3.80, softmax (rows wider than 8192, few rows) 1.50 -> 1.67. The previously shipped "safe" cumsum cached one partial-sum buffer per device and returned wrong results under concurrent streams.
3. **Launch-parameter rules must be swept over M, not fitted to a few shapes** (wave-capacity cliff, `kernelgen-mcp/references/gfx1201/hardware-and-triton-rules.md` 7e): rms_norm held-out 1.28 -> 1.38; on 50 never-swept shapes softmax 1.22 -> 1.53 and layer_norm 1.34 -> 1.36; index_select pad margin (idle programs must pass the multiple by >= 64 waves) 1.52 -> 1.70; gather and the softmax loop kernel were checked and need no change. Framework kernels sit on the cliff at some shapes too.
4. **Decode attention split count** (`7d`): B*Hkv*splits ~ 64, no minimum rows per split: primary 1.76 -> 1.78, held-out 2.0 -> 2.21; a first comparison that used a small input pool (< Infinity Cache) had made the control look better than it was.
5. **Benchmark validity**: per-row spread <= 10 % (utilisation before the run is not enough on a shared card), rotated pools larger than the Infinity Cache, paired comparison in one process, graph capture capped at 32 launches and a watchdog.

## Graph-capture hang (not root-caused)
Two CUDA graphs of 256 captured launches over 256 distinct input tensors, replayed alternately, hung at `graph.replay()` on gfx1201 (observed on two machines, with a Triton two-launch argmax + `torch.argmax`, and once with a trivial one-launch Triton kernel + `torch.argmax`). 32 captured launches per graph did not hang in the same experiments; 15 controlled runs on two idle cards (the same graph pattern with 256 launches: 6 with a trivial Triton kernel, 6 with the two-launch argmax; plus 3 with 32 launches) did not hang. Several earlier "hangs" came from a card-selection bug in the experiment loop (an inherited `HIP_VISIBLE_DEVICES` made the picker renumber devices: `kernelgen-mcp/scripts/amd_pick_gpu.py` now unsets it). The mitigation is the cap plus the watchdog; the cause (hipGraph, driver, Triton launch handling) is open.

## Known limits
- Fitted on bf16 / fp32 and one card model; other dtypes and GPUs are not claimed. A second R9700 workstation (ECC on) reproduced the ratios within ~4 %; absolute microseconds do not transfer (ECC lowers bandwidth by ~10 %).
- The wave-capacity cliff mechanism (occupancy / registers) is a hypothesis; the rules come from sweeps.
- The guarded kernels' graph-slot pool is finite (64 captured launches per process by default, `KERNELGEN_GRAPH_SLOTS`); after that a correct but slower fallback is used.
- The concurrency tests are timing dependent: a pass is evidence, a failure is a bug.
