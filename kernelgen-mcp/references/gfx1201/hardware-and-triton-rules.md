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

# gfx1201 hardware facts and Triton rules

Tags: **[measured]**, **[mechanism]**, **[open]**. Sources are paths in `amd_radeon_kernels`.

## 1. WMMA fragment mapping (gfx12 / RDNA4)

- Wave32. gfx12 WMMA uses **v8 fragments**: for the A/B operand, lane `L` holds row `L & 15` and K half `L >> 4` (8 contiguous K elements per lane). **[measured design basis]** `docs/research/packed_moe_rdna.zh-CN.md` §1.
- gfx11 (W7900) is different: v16 fragments, each lane holds 16 K of its row and lanes 16-31 duplicate; C element `e` maps to row `2e + (L >= 16)`, column `L & 15`. Do not reuse gfx12 layouts on gfx1100.
- **RDNA has no async global-to-LDS copy.** A WMMA fragment reaches registers either straight from global memory or via LDS (global -> register -> LDS -> register). **[measured]**
- Design rule that follows: lay data out so that one contiguous wave read equals one fragment, and the global load can feed WMMA without LDS. This was done by pre-packing weights (MoE, Q8_0, Q4_K, NVFP4); gains were 1.5-2.4x at large T and came from data-feed efficiency, not from HBM. **[measured]** For KernelGen (Triton) this is a hint for the *weight layout the host prepares*, not something `tl.dot` exposes.
- In Triton, `tl.dot` on bf16/fp16 lowers to WMMA on gfx12; `tl.dot` operand layout conversion through LDS is inserted by the compiler. If the profile shows the kernel dominated by LDS traffic, try loading the operand in the dot-operand layout directly or reduce the tile so the operand fits registers. **[mechanism]**

## 2. LDS staging vs direct register loads

- fp8 decode GEMV, N x K = 2048 x 4096, cold: staging `x` in LDS 60.5 us; `x` read directly from global 25.4 us; two rows per warp 26.5 us. 8192 x 2048: 91.9 / 38.0 / 36.6 us. Cause: LDS staging serialises the weight stream behind `__syncthreads`. **[measured]** (`packed_moe_rdna.zh-CN.md` §fp8).
- Rule of thumb: for skinny-M / GEMV-like shapes (M <= 16) that are weight-bandwidth bound, issue **all** weight and activation loads first (many K steps in flight per warp) and avoid a barrier per K chunk. For compute-bound large-M tiles, LDS staging with a pipeline (single LDS buffer, BK = 32 was used for bm = 128) is what worked. **[measured]** (`known_issues.md`: grouped MoE FFN at 16-256 tokens 1.16-1.22x after removing per-chunk barriers.)
- A 4-stage software prefetch on the NVFP4 expert kernel changed nothing. **[measured negative]**
- Consequence: `num_stages` is not a free win. Treat `num_stages` and "stage B through LDS" as search dimensions, and A/B each (see the Triton pitfalls below).

## 3. K-stagger and padding (memory-channel aliasing)

- Mechanism: thread blocks that run concurrently read addresses a large power-of-two stride apart (e.g. weight rows `K/2` bytes apart) at the same K offset, so they hit the same memory channels at the same time. **[mechanism]**
- K-stagger: block with column tile `pid_n` starts its K loop at K-block `(kstg * pid_n) % nkb` and wraps around (`kstg = 7` in the NVFP4 kernels). In Triton:
  ```python
  nk = tl.cdiv(K, BLOCK_K)
  k0 = (pid_n * KSTG) % nk            # KSTG: autotune key, e.g. 0 (off), 3, 7, 16
  for i in range(0, nk):
      kb = (i + k0) % nk
      offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
      ...
  ```
  It changes the floating-point summation order per output tile, so results differ from the unstaggered kernel in the last bits; keep the order a function of the column tile only so that a row is bit-reproducible across M tiles. **[measured]** (`moe_nvfp4_big.h`).
- Effect **[measured]**: bf16 GEMM on the `[N, K]` weight layout, R9700, 88 shapes: NK / hipBLASLt geomean 1.113 -> 0.963 (K-stagger + M=1 GEMV) -> 0.902 (per-shape default tile / stagger codes). Commits `5a7329763`, `ff55320d1` in `amd_radeon_kernels`.
- **Reproduced in Triton on gfx1201 (FlagTree 3.6.0, ROCm 7.2.4, 2026-12-07)**, 128x128x32 tile, 8 warps, bf16, weight `[N,K]`, rotated inputs, min of 25:

  | M, N, K | K pitch | kstg0 | kstg3 | kstg7 | kstg16 | F.linear |
  |---|---|---|---|---|---|---|
  | 512, 4096, 4096 | 8192 B | 246 us | 157 | **150** | 156 | 193 |
  | 2048, 4096, 4096 | 8192 B | 795 | 830 | **609** | 644 | 534 |
  | 192, 4096, 14336 | 28672 B | 404 | 384 | 367 | **341** | 359 |
  | 320, 5120, 27648 | 55296 B | **904** | 918 | 912 | 988 | 767 |

  Findings: (a) up to 1.64x on power-of-two pitches; (b) no gain, and kstg16 worse, at pitch 55296 B (not a power of two); (c) the best `KSTG` differs by shape (7 or 16) and kstg3 was no better than 0 at M=2048, so the value cannot be fixed; (d) on a **`[K,N]` row-major weight** (the `a @ b` layout) the same stagger changed nothing (all four variants within 1%, 4 shapes) - the effect needs the K-contiguous rows of `[N,K]`; (e) even with the best stagger the Triton tile is 14% behind F.linear at M=2048 and 1.2x behind at 320x5120x27648, so stagger closes part of the gap, not all of it.
- **Same experiment on gfx1100 (W7900, same Triton build, `[N,K]` weight, min of 25, run-to-run spread 3-24%)**:

  | M, N, K | K pitch | kstg0 | kstg3 | kstg7 | kstg16 | F.linear |
  |---|---|---|---|---|---|---|
  | 512, 4096, 4096 | 8192 B | 271 us | 236 | **232** | 262 | 329 |
  | 2048, 4096, 4096 | 8192 B | 1078 | 909 | **885** | 1004 | 1021 |
  | 320, 5120, 27648 | 55296 B | 1882 | **1696** | 1753 | 1819 | 2071 |
  | 192, 4096, 14336 | 28672 B | 721 | 678 | **670** | 734 | 360 |

  Compared with gfx1201: stagger helps here too (1.08-1.22x), but (a) it also helps at the non-power-of-two pitch 55296 B where it did nothing on gfx1201, (b) kstg16 was worst on 3 of 4 shapes while it was best at K=14336 on gfx1201, (c) at M=192, K=14336 the Triton tile stays 1.9x behind F.linear (31 vs 63 TFLOP/s; no split-K), and (d) the effects are only 1.1-1.2x against a 4-24% spread, so treat them as plausible, not established. Conclusion unchanged and strengthened: **the best KSTG depends on arch and shape; search it per target, never copy it between parts.** On a `[K,N]` weight stagger again did nothing (4 shapes, within 3%).
- Do **not** hard-code a rule such as "pad when the stride is a multiple of 2 KiB". Held-out test on gfx1151 (299 cells, 82 shapes, protocol frozen before measuring): that rule was near-best in 68.9% of cells; the trivial control "always pad" 96.6% / 88.9%; the 2 KiB unit is too coarse (odd multiples of 1 KiB also gain). **[measured]** (`benchmarks/results/eval_v5_p01_heldout_gfx1151_2026-12-02`). gfx1201 held-out results are in `eval_v5_p01_heldout_gfx1201_2026-12-02`. => Expose stagger and pitch padding as **autotune candidates** (`KSTG in {0, 3, 7}`, row pitch padding in {0, 1 KiB, 2 KiB}) and measure.

## 4. Infinity Cache (IC) working set

- R9700 IC is about 64 MB (W7900 96 MB; public figures, capacity not independently verified in the source repo). A working set below that reports bandwidth above the real HBM read ceiling (~552.7 GB/s on R9700). **[measured]** (`docs/benchmarking.md`).
- Real-model decode cannot use the IC for expert weights: between two touches of the same expert the whole model's layers stream through; modelled LRU hit ~0, best static pinning about 3-11%. **[measured, negative]**
- Therefore: benchmark with a weight pool larger than 64 MB (or rotate buffers), unless the kernel's real deployment keeps its working set resident. Report which. See `benchmark-protocol.md`.

## 5. Roofline anchors

- R9700 read ceiling measured ~552.7 GB/s in the source repo (ROCm 7.14); 572-592 GB/s copy and 610-628 GB/s read-only on ROCm 7.2.4 (validation box). Measure it on the running box (`benchmark-protocol.md` §6b); do not hard-code. **[measured]**
- Gain is set by distance from the byte floor, not by the format: bf16 Triton MoE at small batch is already near HBM bandwidth (no headroom); fp8 Triton (native fp8 WMMA) headroom 1.2-1.6x; int4 Triton WNA16 headroom 3.4-4.9x. **[measured]**
- A fused GEMM chain can be bounded below by something else: per-16-K group-scale folding bounds any fp8 W4A8 kernel at about 41% of the fp8 roof. **[measured]**

## 6. Launch gaps and fusion

- Median gap between consecutive kernels ~3.7 us (133k of 135k gaps in 3-4 us), the same with or without a HIP graph (graphs off cost only 3%). Disabling fusion cost 28%. The lever is **fewer kernels**, not scheduling. **[measured]**
- For decode-size ops (tens of us) a Python wrapper with `contiguous()`, `.to(dtype)`, or a second small kernel can exceed the kernel time. Check Step 3.3 breakdown first.

## 7. Triton / ROCm pitfalls seen on RDNA

| pitfall | evidence | what to do |
|---|---|---|
| One autotune config never finishes compiling (`BLOCK_T=32, num_warps=2, num_stages=3`, 32 x H/2 fp32 tile on 64 threads; the other 56 configs take 0.3 s) on gfx1100; GPU stays idle, process spins in `make_amdgcn` | `known_issues.md` | run the autotune sweep with a per-config compile timeout (see `benchmark-protocol.md` §5) and drop configs that time out. Confirmed on gfx1100; not observed on gfx1201 but cheap to guard. |
| `amdgpu_num_vgpr` / `waves_per_eu` attributes are ignored by hipcc | `diagnostic_cases.md` #5 | do not expect occupancy control through them; check VGPR count in the ISA (`AMDGCN_ENABLE_DUMP=1` / `--save-temps`) instead |
| 232 VGPR leaves one block per CU (attention extend) | `known_issues.md` | registers, not LDS, limit occupancy; shrinking the tile can win |
| VGPR 249 -> 211 raised residency 2 -> 3 blocks per WGP and explained ~60% of a BM=128 gain | v5-p02 NVFP4 tile study | read VGPR from the compiled kernel before blaming memory |
| MIOpen convolutions can return NaN or hang on R9700 containers (ROCm 7.14, 10.1) | `known_issues.md` | in benchmarks / tests avoid MIOpen as reference when possible; compare against an fp32 non-MIOpen path |
| fp32 `atomicAdd` epilogue: 85% of a MoE down-GEMM kernel | `known_issues.md` | write bf16 rows and reduce in a second kernel |
| gfx1201 has fp8/int8 WMMA (gfx1100 does not in the same form) | `README.md` of the repo | only generate fp8-WMMA paths when `arch == gfx1201` |
| `tl.dot` with bf16 atomics unsupported | general Triton | upcast to fp32 for accumulation |

## 7b. GEMM in Triton on gfx1201 (measured in `optimization_analysis/amd_gfx1201/mm/`, bf16, ROCm 7.2.4, FlagTree Triton 3.6)

Layout matters: `torch.mm(a, b)` with `b` row-major `[K,N]` ("KN") and with `b = w.t()` of an `[N,K]` weight ("NK", what `F.linear` uses) behave differently, for hipBLASLt and for Triton. Dispatch on `b.stride(0) == 1`. **[measured]**

| regime | what worked (Triton) | notes |
|---|---|---|
| decode, M <= 64 (bandwidth bound) | tiles of 16-32 rows with **BLOCK_K 64-128**, 4 warps, `num_stages=1` | more bytes in flight per iteration; M=64,K=14336 reached 96% of the measured read ceiling; BK 32 -> 128 was -19% time |
| NK decode | add K-stagger (`KSTG` 3 at M<=16, 7 at M<=128): +16-20% | KN: K-stagger costs ~10% on prefill, no gain at decode |
| mid M (~128-1024) | choose the tile so that **tile count >= 64 CUs** (R9700 has 64): 192 rows with 128x256 gave 32 tiles = 0.43x; 64x128 gave 96 tiles = 0.92x | `tiles = ceil(M/BM)*ceil(N/BN)`; 128x128x64 w8 for 256 < M < 1024 |
| prefill KN | 128x256x32, 8 warps, **`num_stages=2`** | s2 is +5-12% over s1 for big tiles; s3 is worse; GROUP_M 1-16 within +-2% |
| prefill NK | 256x128x32 w8 s1 (N % 128 == 0) or 128x128x64 w8 s1 | s1 ~ s2 here |
| very long K (>= 16384), KN, M <= 384 | **split-K 4**: fp32 partials `[SK,M,N]` + a separate reduce kernel (deterministic), 64x128x64 w4 s1 | M=128 +29-35%, M=192 +16%, M=320 +15-17%, M=256 +8%; **M=512 -11%** (workspace 4x M*N*4 B + reduce outweigh the gain); NK and K < 16384 unchanged. Not a general fix: KN mid-M 100-384 stays at 0.74-0.87x |

Ceiling probes (same tile): `tl.dot` alone ~160 TFLOP/s, loads alone 290-330 TFLOP/s-equivalent, full kernel 95-103: the full kernel costs about the sum, i.e. load and WMMA do not overlap at `num_stages=1` (caveat: noisy probe run). What the HIP kernels do beyond that does **not** port: operand directly into WMMA registers without LDS (`DirectToVgpr`, `GLOBAL_LOAD_TR_B128`), `sched_barrier` interleaving, 64x64 wave tiles, XOR-swizzled LDS. `TRITON_HIP_USE_BLOCK_PINGPONG=1` fails to compile on the 128x256 tile (`TritonAMDGPUBlockPingpong`), `TRITON_HIP_USE_IN_THREAD_TRANSPOSE` showed no effect, `AMDGCN_USE_BUFFER_OPS` is already on by default. Result: Triton reaches ~0.9-1.0x of `torch.mm` on KN and ~1.2x on NK; the library's HIP GEMM stays ahead (warm-start Triton/best 1.0-1.5x). Unsolved: KN mid-M 100-384 (0.77-0.87x), KN very long K (K=27648: 0.72x), K not a multiple of BLOCK_K (0.62x at 3000^3). **[measured]**

## 7c. Decode attention in Triton on gfx1201 (measured in `optimization_analysis/amd_gfx1201/attention_decode/`, bf16 GQA, KV `[B,Hkv,S,D]`)

| situation | what worked | measured |
|---|---|---|
| B x Hq programs < 64 CUs (B=1..2) with a long serial loop over S | **split-KV (flash-decoding)**: partial kernel per (batch, head, split) + a small reduce kernel; ~256 programs target, >= 512 keys per split, <= 16 splits | B=1: 3.8-6x; load-only probe at S=16384: split x8 = 3.3x |
| enough programs already (splits == 1) | single kernel, no workspace, no reduce launch | +3-7% over always splitting |
| GQA (group of G q heads per kv head) | **one program per (batch, kv head, split)**, `tl.dot` over the group padded to 16 rows: K/V read once per group instead of G times | D=64 / G=8: 2x; B>=8 D=128: +5-19%; B=1 +21-55%; G=1: no change |

Result vs the strongest of {SDPA, grouped bmm}: 1.77x geomean (primary) / 2.01x (held-out); B>=8 and D=64 shapes at 96-100% of the measured read ceiling. SDPA(enable_gqa) reaches only ~40% of the read ceiling at decode: use a grouped-bmm composite as the second baseline. Not ported: K/V directly into WMMA operands without LDS, int8/fp8 KV, paged block tables (out of scope). **[measured]**

## 8. Things that look like wins but were not (negative results, keep)

- Merged QKV looked 1.4x slower: harness artifact (two weight copies = 96 MB > IC).
- Wave-quantisation model fitted R^2 0.98 and still predicted the wrong ratio.
- "Cache-capacity cliff" classifier scored 0.81, below the 0.89 majority baseline.
- Native HIP GDN decode was slower than the Triton scan for bs >= 8 (0.065 vs 0.054 ms at bs 8, etc.), so it was not wired in.
- `GGML_CUDA_GRAPH_OPT` (multi-stream in graph) halved decode on this stack.

## 9. Shared scratch buffers and concurrency (2026-12-08)
Any kernel wrapper that keeps a cached scratch/counter/flag buffer per device is wrong as soon as two streams (or two graphs replayed on two streams) overlap: counters interleave and results are silently wrong (measured: cumsum two-kernel path with one cached partial-sum buffer, atomic argmax, atomic-counter cumsum all fail forced-overlap tests). Allocate per call (the caching allocator is graph-safe and cheap), or key the workspace by (device, stream) and, under CUDA-graph capture, hand out per-launch slots from a pool allocated before capture. Never allocate a zero-initialised workspace inside a capture. Test with kernels long enough to overlap (rows of millions of elements on >= 4 streams).

## 7d. Decode attention split count (2026-12-08)
Choose the number of KV splits so that B*Hkv*splits ~ 64 (one program per CU; the optimum was flat up to ~128), capped at 32 splits and at ceil(S/BLOCK_N). Do not impose a minimum number of rows per split: S=600 and S=1000 still gain 1.7-2.1x from 8 splits (a 512-rows-per-split minimum left such shapes at 8 programs). Large B*Hkv (>= 64) -> 1 split (extra splits only add the reduce kernel). Measured on 26 shapes (bf16, D=64/128, G=3..16), see `optimization_analysis/amd_gfx1201/RESULTS.md`.

## 7e. Wave-capacity cliff for row-per-program kernels (2026-12-08) [measured]
A launch whose total number of waves (grid x num_warps) is exactly 2048 (the machine's resident-wave capacity at the kernels' register use) or sometimes 4096 can take ~10-12 us longer than the neighbouring configurations. It only shows on kernels that are otherwise short (< ~15 us): rms_norm M=256 with 8 warps, M=512 with 4 warps; (256,1024) 14.7 us vs 3.15 us at 4 warps. `F.rms_norm` sits on this cliff at M=256, which makes it a weak baseline there. Consequence for any kernel with one program per row: choose `num_warps` so that M*num_warps != 2048, 4096 (and sweep M = 128, 256, 512, 1024, 2048 explicitly, they are where it bites); do not fit a `num_warps` rule to a handful of M values. Not understood: why 4096 stalls for some H and not others (probably register use changes the capacity), so the rule avoids both. Earlier finding with the same mechanism: the pad_grid trick for argmax (`optimization_analysis/amd_gfx1201/argmax/`).

### 7e addendum (2026-12-08, see `optimization_analysis/amd_gfx1201/RESULTS.md`)
The cliff is not exactly "2048 waves": it appears for 2048 total waves when the launch has <= 1024 programs (worst for 128..512 programs, 4-5x on short kernels) and for 4096 waves only when it has <= 512 programs; launches with >= 2048 programs never show it. Severity falls with the kernel's VGPR use (9 regs 4.8x, 47 regs 1.5x, 87 regs 1.1x): consistent with an occupancy-based capacity [mechanism, unproven]. The window extends BELOW the multiple (2040 one-wave programs stall): when padding idle programs, move the total past the multiple by >= 64 waves, not by one row. Applies to: softmax and layer_norm whole-row kernels (shared `_row_num_warps` rule, softmax 1.22 -> 1.53 and layer_norm 1.34 -> 1.36 geomean on unseen shapes), index_select (`margin=64`); not to gather (no spike found) or the softmax loop kernel (16 warps, 1.004x of best). The framework baselines (F.softmax, F.rms_norm, torch.index_select) sit on the same cliff at some shapes: mark such rows.
