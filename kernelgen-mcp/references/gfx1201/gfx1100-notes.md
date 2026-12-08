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

# gfx1100 (Radeon PRO W7900) notes from the walk-through of 2026-12-07


Box: a W7900 workstation (docker container), ROCm 7.2.4, torch 2.10.0+rocm7.2.4, two W7900 (idle, junction 41-54 C throughout), GPU 0 only, `flock`. The container already had upstream ROCm Triton 3.6.0; FlagTree `0.7.0+amd3.6` was installed in a venv (same recipe as on the R9700 box) so both parts use the same Triton build. Load was run in short scripts (a few minutes each, 60-75 s rests; ~8 min of GPU time in total) because of the W7900 device-loss history in `known_issues.md`; no hang occurred.

What was exercised: platform detect snippet (`rocminfo` shows gfx1100), FlagTree install and smoke test, bandwidth measurement, rms_norm launch-overhead diagnosis and `num_warps` sweep, GEMM baseline health, K-stagger on both weight layouts. **Not** exercised: the sustained-vs-burst effect (30% on W7900 per the source repo) and any warm-start lookup (the table exists only for gfx1201; `profiles/gfx1100` was not converted).

| item | gfx1100 (W7900) | gfx1201 (R9700) |
|---|---|---|
| WMMA bf16 instruction | `v_wmma_f32_16x16x16_bf16` with **8-VGPR** A/B operands (`v[60:67]`) | same instruction, **4-VGPR** operands (`v[1:4]`): v8 vs v16 fragments confirmed in the ISA |
| copy bandwidth (read+write, >= 256 MB) | 603-613 GB/s | 572-592 GB/s |
| read-only `sum` | 673-701 GB/s | 610-628 GB/s |
| eager Triton launch, rms_norm decode | 6.1 us (host-dependent) | 16.9 us |
| rms_norm decode, Triton graph vs `F.rms_norm` | 3.4 vs 5.2 us (0.65x) | 3.1 vs 4.9 us (0.63x) |
| rms_norm best `num_warps` | 8-16; default 4 within 10%; 1 warp 1.7x slower at H=8192 | 4-16; default 4 within 5%; 1 warp 2.3x slower |
| rms_norm prefill [8192,8192] Triton / F.rms_norm | 0.93 | 0.92 |
| `torch.matmul` pathological? | no (74-76 TFLOP/s) | no (130-140 TFLOP/s) |
| simple Triton 128x128x32 GEMM vs `torch.matmul` (`[K,N]`) | **0.97-1.03x** (67-77 TFLOP/s) | 0.69-0.72x |
| K-stagger, `[K,N]` weight | none | none |
| K-stagger, `[N,K]` weight | 1.08-1.22x; also at pitch 55296 B | 1.31-1.64x only at power-of-two pitch |

Implications recorded in the skill: IC threshold and launch overhead are per arch / per host; the gfx1201 warm-start ratios (Triton 1.2-1.8x behind the best implementation for GEMM) do **not** apply to gfx1100, where a plain Triton GEMM already matches `torch.matmul` - a W7900 warm-start table would have to be generated separately (the extraction script is arch-specific in its paths but not in its logic).

Limits: one W7900, one run per shape, spreads up to 24% on some GEMM rows (W7900 clock behaviour), correctness against an fp32 reference with a loose tolerance.

---

