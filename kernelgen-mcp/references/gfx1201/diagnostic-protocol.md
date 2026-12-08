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

# Hypothesis-driven diagnosis (Step 3.3b)

Adapted from `amd_radeon_kernels/docs/research/diagnostic_cases.md`. The first explanation of a performance anomaly was wrong in most recorded cases; the experiment that showed it cost minutes where a wrong rewrite would have cost days.

## Protocol (run it before asking MCP for a new version)

1. **Observation.** One sentence: what is slower / faster than expected, by how much, on which shapes.
2. **Competing explanations (>= 2).** Draw from the mechanism classes below. Never carry a single hypothesis.
3. **Predictions.** For each explanation, write an observable that it predicts and the others do not (e.g. "time scales with bytes" vs "time scales with launches").
4. **Cheapest discriminating experiment.** Prefer: time a variant that removes one thing (no loads, no compute, single weight copy, no wrapper). **Diagnostic kernels may return wrong values; they never enter the performance ranking.**
5. **Decide.** Keep or reject each; log rejected hypotheses with the scope in which they were refuted.
6. **Act.** Only then change production code, targeting the surviving explanation. Final numbers come from correct implementations only.
7. **Stop rule.** If every hypothesis is refuted and every code variant is neutral or slower (case 5: no-loads ceiling equalled Triton's whole kernel), record a negative result and **stop**; do not iterate to the cap.

## Output format (goes into the optimization log and into `func_desc`)

```
Observation: ...
H1: <explanation>   predicts: <observable>
H2: <explanation>   predicts: <observable>
Experiment: <what, cost>   Result: <numbers>
Verdict: H1 rejected (scope: ...), H2 kept
Action: <the one change>
```

## Mechanism classes (independent; a method covering one is overfitted)

| class | typical symptom | cheap experiment | example |
|---|---|---|---|
| harness cache residency | merged vs separate flips with weight copies | hold ONE weight copy | #1b: two copies 96 MB > 64 MB IC |
| kernel launch heuristic | wins at some shapes, loses at others | time every tile variant over (M, N, K) | #2: M-only tile picker up to 1.76x off best at wide N |
| cross-kernel layout contract | fusion slower than expected | probe that reads the layout in place (wrong values, same traffic) | #3: the copy making halves contiguous was the cost |
| model that does not explain | fitted model, wrong prediction | compare the model's predicted ratio with the measured one | #4: R^2 0.98, predicted 1.000 vs measured 1.10 |
| rule weaker than trivial baseline | heuristic classifier | compare with the majority / always-X baseline | #4b: 0.81 < 0.89; gfx1151 pad rule 68.9% vs always-pad 96.6% |
| instruction level (VGPR / occupancy) | code variants all neutral | no-loads ceiling; per-stage ablation; read VGPR from ISA | #5: stop |
| stage serialisation | dequant / loads not overlapped | ablate each stage | #6: dequant 40% + loads 40% serialised, fix 1.03-1.14x |
| environment / hardware | unrelated ops hang | isolate per op, blocking launches, kernel log | #7: host-level failure |
| measurement noise | "neutral" ablations reverse later | interleaved min of hundreds of launches | #8 |
| weak test oracle | wrapper "passes" | independent fp32 reference; malformed outputs | #9, #9b |
| unchecked interface contract | silent wrong values on pitched / offset views | run on a pitched view and compare with dense | #10 |

## Experiments that are cheap on gfx1201 and worth running first

- **Ceiling probes**: (a) no-loads kernel (compute only), (b) no-compute kernel (loads only), (c) loads-only with data resident in L1. If (a) already equals the whole baseline, the kernel is compute-bound and memory tricks are pointless; if (b) is close to the full time, it is memory bound and the question is bytes and overlap.
- **Single-copy vs multi-copy weights** (cache residency).
- **KSTG sweep** `{0, 3, 7}` and pitch `{0, +1 KiB, +2 KiB}` (channel aliasing candidates; treat as search, not rule).
- **Wrapper vs kernel**: time the bare Triton launch vs the full wrapper (use the Step 3.3 breakdown).
- **Launch count**: count kernels per op in a profiler trace; each extra kernel costs ~3.7 us of gap.
- **Roofline**: compute `bytes_min / 552 GB/s` and `flops / measured_peak` (see `hardware-and-triton-rules.md` §5); if the current kernel is within ~15% of the larger, stop (Step 3.0 gate).

## Case added 2026-12-08: a launch parameter that "looks tuned" but was fitted to 5 shapes
Symptom: a held-out shape is 1.5-4x slower than the best alternative configuration, and a naive control kernel with a different `num_warps` beats the tuned one. Hypotheses to separate: (a) num_warps / tile rule only valid on the fitted shapes, (b) wave-capacity cliff (grid x num_warps = 2048 or 4096 waves), (c) the baseline itself is on the cliff. Cheapest discriminating experiment: sweep num_warps in {1,2,4,8,16} for ~10 values of M (include 128, 256, 512, 1024, 2048) and 3 values of H; a 10-12 us plateau at specific (M, num_warps) pairs identifies (b)/(c). See hardware-and-triton-rules.md 7e and `optimization_analysis/amd_gfx1201/RESULTS.md`.
