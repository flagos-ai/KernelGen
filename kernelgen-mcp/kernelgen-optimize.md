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


# Triton Kernel Optimization Skill (MCP optional)

Optimize Triton kernels with a verified loop: measure, diagnose, propose **one** change, verify, keep or roll back.

The loop itself (environment, tests, benchmark, diagnosis, verification, rollback, report) always runs locally. Only the step that **proposes new code** has two interchangeable providers, selected as `PROPOSER`:

| `PROPOSER` | who writes the candidate | when |
|---|---|---|
| `mcp` | the `optimize_kernel` tool of the `kernelgen-mcp` server (a single LLM pass; it does not verify or iterate) | default on platforms the server supports (nvidia, huawei, haiguang, moore, tianshu, muxi, enflame, sunrise, qingwei, ...) when the tool is available |
| `local` | the agent running this skill, following the local-proposer protocol in Step 3.5L | default on AMD (the server has no AMD backend: `device="amd"` is rejected), when the MCP server is not configured or unreachable, or when `--proposer=local` is given |

Acceptance never depends on who proposed the code: every candidate goes through the same correctness oracle and benchmark (Steps 3.6-3.8).

**Paths.** Relative paths in this file (`references/gfx1201/...`, `scripts/...`) are relative to the skill directory, i.e. the directory that contains `SKILL.md` and this file (locate it with Glob `**/skills/kernelgen-flagos/SKILL.md` if needed). Evidence for the platform rules (per-operator kernels, tests, benchmarks, results) lives in the KernelGen repository under `optimization_analysis/amd_gfx1201/` and is **not** installed with the skill; nothing in the workflow depends on it.

## Prerequisites

- `kernelgen-mcp` MCP server: **optional**. Needed only for `PROPOSER=mcp` (see above). Without it the skill runs with `PROPOSER=local`; nothing else changes
- Python environment with `torch` and `triton` installed (dynamically detected in PHASE 0)
- If the operator code imports flag_gems, `flag_gems` must also be installed (detected in PHASE 0)

## Arguments

- `$ARGUMENTS` - Space-separated parameters:
  1. Operator directory path (required)
  2. Target speedup ratio (optional, default 1.2)
  3. Maximum optimization iterations (optional, default 10)
  4. `--proposer=auto|mcp|local` (optional, default `auto`): `auto` picks `mcp` when the tool is available and the platform is supported, otherwise `local`. `--proposer=mcp` on AMD is allowed (omit `device`) but expected to give generic, not AMD-specific, code

Examples:
- `/optimize-triton-mcp /path/to/rot90` — Default target 1.2x, max 10 iterations
- `/optimize-triton-mcp /path/to/rot90 1.5` — Target 1.5x, max 10 iterations
- `/optimize-triton-mcp /path/to/rot90 1.5 20` — Target 1.5x, max 20 iterations

---

## Optimization Workflow

### PHASE 0: Environment Detection & Initialization

**Step 0.-1: Detect GPU Platform (before anything else)** ⭐

Decide `PLATFORM` first; every later AMD-specific step is skipped when it is `nvidia`/other.

```bash
if command -v rocminfo >/dev/null 2>&1 && rocminfo 2>/dev/null | grep -q "gfx"; then
  GFX_ARCH=$(rocminfo 2>/dev/null | grep -o -m1 "gfx[0-9a-f]*" | head -1)
  case "$GFX_ARCH" in gfx1201|gfx1100|gfx1151) PLATFORM="amd-$GFX_ARCH";; gfx9*) PLATFORM=amd-cdna;; *) PLATFORM=amd-other;; esac
  echo "PLATFORM=$PLATFORM GFX_ARCH=$GFX_ARCH"
  command -v rocm-smi >/dev/null && rocm-smi --showproductname --showuse 2>/dev/null | head -20
  cat /opt/rocm/.info/version 2>/dev/null || hipconfig --version 2>/dev/null   # ROCm version (record it)
elif command -v nvidia-smi >/dev/null 2>&1; then
  echo "PLATFORM=nvidia"
else
  echo "PLATFORM=unknown"
fi
```

| `GFX_ARCH` | Part | `PLATFORM` value | Knowledge base |
|---|---|---|---|
| `gfx1201` | Radeon AI PRO R9700 (RDNA4) | `amd-gfx1201` | `references/gfx1201/` (this repo, next to this file) |
| `gfx1100` | Radeon PRO W7900 (RDNA3) | `amd-gfx1100` | no warm-start table; use the generic rules in `benchmark-protocol.md` and the gfx1100 findings in `references/gfx1201/gfx1100-notes.md`; do **not** apply gfx1201 hardware rules (v8 fragments, fp8/int8 WMMA) |
| `gfx1151` | RDNA3.5 | `amd-gfx1151` | same as gfx1100 |
| other `gfx9*` (CDNA) | Instinct | `amd-cdna` | not covered |
| other | | `amd-other` | not covered |

When `PLATFORM` starts with `amd`:
- The PyTorch "CUDA" API is the HIP backend: `torch.cuda.is_available()` is `True` and `torch.version.hip` is set (`torch.version.cuda` is `None`). Do not treat `cuda=None` as "no GPU".
- Record `GFX_ARCH`, the ROCm version, the device name, and whether another process is using the GPU (`rocm-smi --showuse`). On a shared machine **select an idle GPU and lock it** before timing. `rocm-smi` card numbers and HIP/torch device numbers are **not the same ordering** (observed on an 8-GPU R9700 host: HIP 0 = card 3, HIP 3 = card 1, HIP 5 = card 6), so map by PCI bus:
  ```bash
  rocm-smi --showbus | grep PCI                      # card -> bus, e.g. GPU[1] 0000:23:00.0
  python -c "import torch;[print(i, hex(torch.cuda.get_device_properties(i).pci_bus_id)) for i in range(torch.cuda.device_count())]"   # HIP index -> bus (decimal bus number)
  rocm-smi --showuse                                 # sample 3 times; pick a card at ~0%
  export HIP_VISIBLE_DEVICES=<hip index of that bus>; flock /tmp/gpu_bus<hex>.lock <cmd>
  ```
  Use `scripts/amd_pick_gpu.py` (maps cards by PCI bus, `--exclude` for devices other agents use) and `scripts/amd_run_on_idle.sh` (waits for an idle card, then runs under a per-device lock); tenants move between cards, so a card that was idle a minute ago may not be. Print `torch.cuda.get_device_properties(0).pci_bus_id` at the start of every run and sample `rocm-smi --showuse` for that card before and after each benchmark; discard a measurement taken while another process was using the card. If no card is idle, say so and report the timings as noisy.
- **Do not guess unknown boards**: if `GFX_ARCH` is not in the table above, say so and continue with generic rules only.
- **Select `PROPOSER`** (log it): `local` if `--proposer=local`; else `mcp` if `--proposer=mcp`; else (`auto`) `mcp` only when the tool `mcp__kernelgen-mcp__optimize_kernel` is available in this session **and** `PLATFORM` does not start with `amd`; otherwise `local`. Also record why (e.g. `local: platform amd-gfx1201, server has no AMD backend`).
- If `PLATFORM == amd-gfx1201`, read `references/gfx1201/README.md` now (provenance and validity rules), and keep `references/gfx1201/warmstart/warmstart.json` available for Step 3.0.

**Step 0.0: Dynamically Detect Python Environment** ⭐

**Step 0.0a: Try Current Python**

```bash
python -c "
import torch, triton
print('torch=' + torch.__version__)
print('triton=' + triton.__version__)
print('cuda=' + str(torch.version.cuda))
print('cuda_available=' + str(torch.cuda.is_available()))
"
```

- If successful → `PYTHON_CMD=python`, continue
- If failed (import error) → proceed to Step 0.0b

**Step 0.0b: Scan Conda Environments**

```bash
for env in $(conda env list --json | python -c "import sys,json; print('\n'.join(json.load(sys.stdin)['envs']))"); do
  name=$(basename "$env")
  if conda run -n "$name" python -c "import torch, triton" 2>/dev/null; then
    echo "FOUND_ENV=$name"
    break
  fi
done
```

- Found → `PYTHON_CMD=conda run -n {found_env} python`
- Not found → proceed to Step 0.0c

**Step 0.0c: Auto-create Environment (only if both 0.0a and 0.0b fail)**

**0. AMD / ROCm platform (`PLATFORM` starts with `amd`): skip the CUDA steps below**

Do not install a CUDA wheel on a ROCm machine. Instead:
```bash
cat /opt/rocm/.info/version 2>/dev/null || hipconfig --version      # ROCm version
${PYTHON_CMD:-python} -c "import torch; print(torch.__version__, torch.version.hip)"   # ROCm build of torch has a hip version
```
- **Verified recipe (FlagTree AMD, Triton 3.6; R9700 / ROCm 7.2.4 / torch 2.10, 2026-12-07)**: the prebuilt wheel works without a source build:
  ```bash
  python3 -m venv --system-site-packages ~/ft_venv && . ~/ft_venv/bin/activate
  # if torch lives in another venv, make it importable (the FlagTree wheel then wins because the venv's own site-packages come first):
  echo /opt/venv/lib/python3.12/site-packages > ~/ft_venv/lib/python3.12/site-packages/zz_torch.pth
  pip install "flagtree===0.7.0+amd3.6" --index-url=https://resource.flagos.net/repository/flagos-pypi-hosted/simple
  python -c "import triton; print(triton.__version__)"   # 3.6.0 ; tl.dot(bf16) emits v_wmma_f32_16x16x16_bf16 on gfx1201
  ```
  The wheel is built for Python 3.12 (`cp312`); the vendor image tag says torch 2.11 / ROCm 7.2.3 / gfx1100, but it compiled and ran correctly on gfx1201 with torch 2.10 / ROCm 7.2.4. A source build (`FLAGTREE_BACKEND=amd`, see https://github.com/flagos-ai/FlagTree) is the fallback for other Python/Triton versions. Using a venv keeps the system Python untouched; `pip uninstall triton` is not needed if none is installed.
- Prefer reusing an existing ROCm PyTorch (e.g. inside a `rocm/pytorch` container) and install only what is missing (`pytest`, `numpy`, and Triton **if** `import triton` fails: use the Triton that matches the installed ROCm torch, e.g. `pytorch-triton-rocm` from the same index as the torch wheel; never `pip install triton` from the CUDA index over a ROCm torch).
- If no ROCm torch exists, find the matching ROCm wheel index for the detected ROCm version on https://pytorch.org/get-started/locally/ ; if it is unclear, ask the user instead of guessing.
- Verify: `torch.version.hip` is not `None`, `torch.cuda.is_available()` is `True`, and a trivial `@triton.jit` kernel runs.

**1. Detect CUDA Version (NVIDIA only)**

```bash
nvidia-smi | grep -oP "CUDA Version: \K[\d.]+"
```

Fallback:
```bash
nvcc --version 2>/dev/null | grep -oP "release \K[\d.]+"
```

**2. Create Conda Environment and Install Base Dependencies**

```bash
ENV_NAME="triton_opt_env"
conda create -n ${ENV_NAME} python=3.10 -y
```

**3. Install PyTorch (select wheel based on CUDA version)**

| CUDA Version | Install Command |
|-------------|----------------|
| 11.8 | `conda run -n ${ENV_NAME} pip install torch --index-url https://download.pytorch.org/whl/cu118` |
| 12.1 | `conda run -n ${ENV_NAME} pip install torch --index-url https://download.pytorch.org/whl/cu121` |
| 12.4+ | `conda run -n ${ENV_NAME} pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| Uncertain | Ask the user |

**4. Install Triton and Test Dependencies**

```bash
conda run -n ${ENV_NAME} pip install triton pytest numpy
```

**5. Verify Installation**

```bash
conda run -n ${ENV_NAME} python -c "
import torch, triton
print('torch=' + torch.__version__)
print('triton=' + triton.__version__)
print('cuda_available=' + str(torch.cuda.is_available()))
"
```

- Success → `PYTHON_CMD=conda run -n ${ENV_NAME} python`
- Failure → report error and abort

**Step 0.0d: Check FlagGems Dependency (on demand)** ⭐

Check if operator source code imports flag_gems:

```bash
grep -l "import flag_gems\|from flag_gems" <operator_path>/*.py 2>/dev/null
```

If the operator code depends on flag_gems, ensure it is installed:

```bash
${PYTHON_CMD} -c "import flag_gems; print('flag_gems=' + flag_gems.__version__)" 2>&1
```

- Already installed → continue
- Not installed → install FlagGems following these steps:

**FlagGems Installation Process** (ref: https://github.com/FlagOpen/FlagGems):

1. Locate FlagGems project directory:
```bash
for candidate in "../FlagGems" "../../FlagGems" "../../flagems/FlagGems"; do
  if [ -f "$candidate/pyproject.toml" ] && grep -q "flag.gems" "$candidate/pyproject.toml" 2>/dev/null; then
    echo "FLAGGEMS_ROOT=$(cd "$candidate" && pwd)"
    break
  fi
done
```

2. Install build dependencies:
```bash
${PYTHON_CMD} -m pip install -U scikit-build-core>=0.11 pybind11 ninja cmake
```

3. Install FlagGems in editable mode (pure Python, no C extension compilation):
```bash
cd ${FLAGGEMS_ROOT} && ${PYTHON_CMD} -m pip install --no-build-isolation -e .
```

4. Install test dependencies:
```bash
${PYTHON_CMD} -m pip install "pytest>=7.1.0" "numpy>=1.26" "scipy>=1.14" PyYAML sqlalchemy packaging
```

5. Verify installation:
```bash
${PYTHON_CMD} -c "
import flag_gems
print('flag_gems=' + flag_gems.__version__)
print('device=' + str(flag_gems.device))
"
```

If the above steps fail (cannot locate project directory or installation error), ask the user: `FlagGems is not installed. Please provide the FlagGems repository root path, or install it manually and retry.`

**Step 0.0e: Record Environment Variables**

All subsequent commands use `${PYTHON_CMD}` instead of hardcoded `python`.

**Step 0.1: Create Output Directory**
```bash
OUTPUT_DIR="<operator_path>_mcp_output_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR/iterations"
```

**Step 0.2: Initialize Version Management & Optimization Log**

Maintain the following runtime state (tracked in memory, with file backups):

```
# Version management
safe_version_code = None       # Latest Triton code that passed correctness tests
safe_version_speedup = None    # Speedup of the safe version
best_version_code = None       # Code with the best historical speedup
best_version_speedup = 0       # Best historical speedup

# Optimization log (list, appended each iteration)
optimization_log = []
# Each record format:
# {
#   "iteration": 1,
#   "action": "Optimization description, e.g.: Increased BLOCK_SIZE from 128 to 256",
#   "correctness": true/false,
#   "speedup": 1.05 or null (when correctness fails),
#   "status": "applied" / "rolled_back" / "fixed_then_applied"
# }
```

**Step 0.3: Version File Backup Rules**

Whenever safe_version is updated, also back up the code to `$OUTPUT_DIR/iterations/`:
```bash
cp *_triton.py "$OUTPUT_DIR/iterations/triton_iter_{N}_safe.py"
```
This ensures rollback doesn't depend on memory and has reliable file backups.

---

### PHASE 1: Pre-checks

**Step 1.1: Verify Directory Structure**

Check required files:
- `*_triton.py` - Triton implementation (required)
- `*_torch.py` - PyTorch baseline (required)
- `test_*.py` or `*_test.py` - Test file (required, abort if missing)
- `benchmark_*.py` or `*_benchmark.py` - Performance test (required)

**Step 1.2: Read and Analyze Source Files**

Read all files, focusing on the following:

**1.2a: Triton Code Analysis**
- Identify kernel functions and wrapper functions
- Check for known code defects (e.g., function name reference errors, undefined variables)
- Record current BLOCK_SIZE, num_warps, and other configurations

**1.2b: Triton Compatibility Pre-check (Important!)**

Before starting optimization, identify the following Triton limitations and record them to avoid repeated pitfalls:

| Feature | Supported dtypes | Unsupported dtypes |
|---------|-----------------|-------------------|
| `tl.atomic_add` | float32, float16, int32 | **bfloat16**, int8, int16, int64, float64 |
| `tl.atomic_max/min` | int32, int64 | All floating-point types |
| `tl.atomic_cas` | int32, int64 | Floating-point types |

Record these limitations as `dtype_constraints`, passed as constraints in subsequent optimization and MCP calls.

**1.2c: Benchmark Review (Important!)** ⭐

**Must review benchmark code before running benchmarks**, checking for these issues:

1. **Fairness check**: Are PyTorch baseline and Triton implementation measured on the same device?
   - Check for `.cpu()` calls causing PyTorch to be measured on CPU while Triton runs on GPU
   - If found, **fix the benchmark immediately** so both use `triton.testing.do_bench` on GPU
2. **Data scale check**: Are the tensor sizes large enough?
   - Too small sizes (e.g., 64 elements) are dominated by kernel launch overhead and can't show Triton's advantage
   - Recommend at least 1K~16K level update counts
3. **Measurement method check**: Is `triton.testing.do_bench` or `torch.cuda.Event` properly used for GPU timing?
   - `time.perf_counter()` is only suitable for CPU timing, not GPU kernel timing
4. **Warmup check**: Are there enough warmup iterations (recommend ≥10)?

5. **(AMD only, `PLATFORM` starts with `amd`) Measurement-validity check** — follow `references/gfx1201/benchmark-protocol.md`:
   - **Cache residency**: compute the per-call working set. If it is below ~64 MB (R9700 Infinity Cache), the benchmark measures IC-resident data: rotate inputs / use a pool > 128 MB, or record `cache_mode=hot` and report that the number is not HBM-representative. Candidate and baseline must hold the same number of weight copies.
   - **Statistic**: single-launch events, >= 200 launches, interleave candidate and baseline, report min and median; differences under 3% are a tie. `triton.testing.do_bench` batch averages are not enough on their own for A/B decisions below ~10%.
   - **Baseline health**: for GEMM-like or bandwidth-bound baselines compute efficiency (TFLOP/s or GB/s vs the card's observed peak, 552 GB/s read on R9700). An unusually slow baseline (< ~35% on a large shape) may be a pathological hipBLASLt solution, not a fast Triton kernel: time a second reference and flag the baseline `suspect/unhealthy` before claiming speedup (ROCm 7.14 / 10.1 are affected; 7.2.4 was not).
   - **Autotune guard**: every autotune config compile must have a timeout (suggested 60 s); drop configs that time out.
   - **Oracle**: reference independent of the candidate (fp32), shape/dtype equality, `isfinite`, and proof the new kernel was actually launched.
   Record `{rocm, torch, triton, gfx_arch, working_set_MB, cache_mode, stat, baseline_health}` in the optimization log for every benchmark.
6. **Extend the test file in Phase 1 if its oracle is weak** (this is allowed here and only here; from PHASE 2 on tests are protected): add non-power-of-two sizes (e.g. 2880, 3000), odd batch sizes (e.g. 33), structural assertions (`shape`, `dtype`, `device`, `isfinite`), and large-magnitude inputs. Generated tests usually cover power-of-two sizes only. Log the added cases.
7. **Harness and speedup definition**: copy `scripts/amd_bench.py` next to the operator (the benchmark imports it). Define `speedup` against the **strongest available baseline** (e.g. `F.rms_norm`, `F.scaled_dot_product_attention`, `torch.matmul`), keep the contract baseline (`*_torch.py`) as a second column, and print one machine-readable summary line (e.g. `GEOMEAN_SPEEDUP_VS_FUSED=1.2417`).

If benchmark issues are found, **fix them before PHASE 2** and record the fixes in the optimization log.

---

### PHASE 2: Correctness Loop (max 3 iterations)

**Step 2.1: Run Tests**
```bash
cd <operator_path> && ${PYTHON_CMD} -m pytest test_*.py -v 2>&1
```

**Step 2.2: Tests Pass → Save as safe_version, proceed to PHASE 3**

Save current code as `safe_version_code` and also set as `best_version_code`.
Back up file to `$OUTPUT_DIR/iterations/triton_iter_0_safe.py`.

**Step 2.3: Tests Fail → Fix (MCP or local)**

`PROPOSER=local`: read the failing test output, identify the cause (check shapes/dtypes/masks/non-power-of-two sizes first), and fix **only the kernel or wrapper**, never the tests; save as a new iteration file and re-run Step 2.1. Same limit of 3 attempts.

`PROPOSER=mcp`: call the `mcp__kernelgen-mcp__optimize_kernel` tool with the `check_result` parameter to fix:

```
Use MCP tool: mcp__kernelgen-mcp__optimize_kernel

Parameters:
- kernel_name: Operator name (extracted from filename or directory name)
- triton_code: Complete code of the current Triton implementation
- func_desc: Operator function description (optional)
- check_result: Dictionary containing error information, format:
  {
    "success": false,
    "error": "Error stack trace",
    "test_case": "Description of the failed test case"
  }

Returns:
- triton_code: Fixed Triton code
```

---

### PHASE 3: Performance Optimization Loop (max {max_iterations} iterations, default 10)

**Step 3.0: Headroom Gate and Warm-start Lookup (AMD gfx1201 only; skip otherwise)** ⭐

Run once before the first iteration, then again if the shape set changes. The purpose is to avoid spending iterations on a kernel that is already near its ceiling and to seed the search with what was measured on this card.

1. **Roofline.** Measure the ceilings on the running box first (`copy_` and `sum` over > 256 MB, and a large `torch.matmul`; see `benchmark-protocol.md` §6b; the 552 GB/s figure from the source repo was exceeded by 10-15% on ROCm 7.2.4). For the operator's representative shapes compute `t_mem = bytes_min / bw_measured` and `t_cmp = flops / peak_measured`; `t_floor = max(t_mem, t_cmp)`. Shapes whose per-call traffic fits the Infinity Cache (R9700 ~64 MB, W7900 ~96 MB; a W7900 rms_norm [2048,4096] ran at ~1.7 TB/s, i.e. IC-resident) are skipped by the bandwidth gate. For **launch-bound** shapes (a few us, graph mode) the floor is the time of an **empty kernel with the same launch configuration measured on this box** (`k(...): pass`, ~2.6 us on the R9700): apply the same 15% rule against it. Warm-start absolute times are not a target for such shapes (a table value of 2.53 us was *below* this box's empty-kernel floor of 2.62 us); use only the table's ratios. Stop only if **every** representative shape, including the launch-bound ones, is within 15% of its floor. Compare with the current Triton time `t_cur`. If `t_cur <= 1.15 * t_floor` on all representative shapes, record `roofline_stop` in the log and go to PHASE 4 (this is a result, not a failure). `bytes_min` must be a real lower bound (each input/output byte once). If the bound is uncertain, skip the stop and continue.
2. **Warm-start lookup.** If the operator (or a close relative) appears in `references/gfx1201/warmstart/warmstart.json`, find the rows with matching dtype and nearest shape (exact match preferred; never extrapolate across a regime change such as M=1 vs M>=64). Extract: `best_impl` family (HIP / hipBLASLt / Triton), `best_ms`, `triton_ms`, `triton_over_best`.
   - `triton_over_best ~ 1.0`: Triton is already the best measured implementation on this card for that shape. Treat `triton_ms` as the target to match, not beat; stop early if reached.
   - `triton_over_best` clearly > 1 (e.g. >= 1.3): a non-Triton implementation is faster. Do not promise to reach `best_ms` in Triton; use `triton_ms` as the realistic ceiling and note it in the report.
   - No row: say "no warm-start available" and continue.
   - Always check the row's `toolchain` against the running ROCm; if they differ, mark the numbers stale. Validated 2026-12-07 on ROCm 7.2.4 vs the 7.14 table: **ratios transfer, absolute times do not reliably**. GEMM `triton_over_best` 1.37 (table) vs 1.30-1.42 (measured), best-impl times within 3%; rms_norm prefill Triton 0.87-0.93x of the table's ms (faster on 7.2.4), decode graph-mode 3.1 us vs 2.5 us. Use the table for the *ratio* and the target ordering; re-measure the absolute baseline.
   - Match the measurement mode to the row's `reason` (`graph` vs `cold`/eager) before comparing; eager Triton launches add ~13 us (see `benchmark-protocol.md` §2).
3. Put the findings in `warmstart_context` for Step 3.4 (they are hints for the proposer and for target setting, not constraints).

**Step 3.1: Run Benchmark**
```bash
cd <operator_path> && ${PYTHON_CMD} benchmark_*.py 2>&1
```

Parse benchmark output, extract PyTorch time, Triton time, and speedup for each input size.
Record current overall speedup, update `safe_version_speedup`.
If this is the first benchmark, also record as `initial_speedup`.

**Step 3.2: Check Exit Conditions**

- **Paired comparison.** Compare versions with both candidates and the baseline interleaved in **one process** (`scripts/amd_bench.py`), not across separate runs; absolute numbers from different runs drift by ~10% and a contested card can distort one run only. Flag rows with spread > 10% as NOISY and re-run them on another card. In graph mode the harness cycles the input pool inside one graph (fixed 2026-12-07: with `inner=1` every replay reused the same buffers and small working sets stayed Infinity-Cache-resident) but captures **at most 32 launches per graph** (a 256-launch capture over 256 buffers hung, see `references/gfx1201/benchmark-protocol.md` 2c); `bench()` also runs under a per-call watchdog, so run graph-mode benchmarks under an outer `timeout -s KILL` too and treat any hang as a defect to explain, not a flaky run.
- **Do not ship a conservative fallback because of an unexplained hang.** Before declaring a faster candidate "unsafe", separate "the candidate hangs" from "my harness hangs": rerun the candidate AND a trivial Triton kernel / the baseline with the same capture pattern (cap 32 launches per graph, eager mode, short watchdog, idle card). If the candidate is clean under the capped harness, re-evaluate and ship it; if only an atomic/spin-wait/co-residency variant is faster, keep it unshipped. (2026-12-08: argmax shipped a config-only version over a two-launch split-row kernel for a harness hang; a no-skill control agent that wrote the same two-launch kernel beat the shipped version 2.85 vs 2.11. See `optimization_analysis/amd_gfx1201/RESULTS.md` (KernelGen repository).)
- **Kernels with atomics or cross-block waiting are shipped only guarded, never shared.** A faster variant that uses a global counter/flag workspace or spins on other blocks may be delivered only when all of these hold and are recorded in the report: (1) the workspace is per (device, stream) in eager mode and per captured launch (pre-allocated outside capture) under CUDA-graph capture, with a stateless fallback path when a guard refuses; (2) a forward-progress argument for every wait (ticket order, or all blocks co-resident by construction) plus a kill switch env var; (3) a concurrency test that FORCES overlap (long kernels on >= 4 streams, two graphs replayed on two streams, eager + graph) which the unguarded version fails and the guarded one passes; (4) the operator's normal tests with the guard path and the fallback path; (5) a paired comparison against the previously shipped version. Also check the *existing* shipped version for hidden shared state (a per-device cached scratch buffer is shared state): the shipped cumsum of 2026-12-07 had one and returned wrong results under concurrent streams. See `optimization_analysis/amd_gfx1201/` (KernelGen repository).
- **Launch-parameter rules must be swept over M, not fitted to a few shapes.** For one-program-per-row kernels, sweep `num_warps` on M in {1, 8, 64, 128, 256, 512, 1024, 2048, 8192} and at least three hidden sizes, and keep any rule away from configurations whose total waves (M x num_warps) equal 2048 or 4096 (wave-capacity cliff, `references/gfx1201/hardware-and-triton-rules.md` 7e). Validate on shapes that were never swept. The same sweep found the problem in softmax (BLOCK-only rule 1.23x of best, up to 4x), layer_norm and index_select (an idle-program pad of one row is not enough: pad past the multiple by >= 64 waves); the shipped rms_norm rule of 2026-12-07, fitted to 5 shapes, was up to 4.7x slower than the best choice on mid M. Frameworks' own kernels sit on the cliff at some shapes too: mark such rows as 'baseline on cliff' instead of quoting the ratio.
- **Sweep winners are biased up** (best of many configs vs one baseline): re-measure any rule in a separate paired benchmark and on held-out shapes; a threshold changed after seeing a held-out regression is no longer held out (say so).
- **Noise-aware comparison.** Repeat the benchmark (>= 2 runs in the same session; the harness already interleaves candidates) and compare using the noise band: a change is an improvement only if it beats the previous version by more than `max(3%, 2 x spread)`; smaller differences are ties (keep the previous version). Identical code can differ by ~2% between interleaved functions, and the initial version may already sit at the target (observed: 1.1969 and 1.2023 for the same code against a 1.2 target). "Target reached" requires the **lower** of the repeated measurements to meet it.
- Target speedup reached → update `best_version`, proceed to PHASE 4
- Reached `max_iterations` → restore `best_version_code` to file, proceed to PHASE 4
- Current speedup > `best_version_speedup` → update `best_version_code` and `best_version_speedup`

**Step 3.3: Profiling Analysis (execute on first iteration and key iterations)** ⭐

Before the first optimization, and when speedup shows no improvement for 2 consecutive iterations, perform profiling analysis to precisely locate bottlenecks.

**Method**: Insert `torch.cuda.Event` timing points at key positions in the wrapper code, measuring:
1. **Index preprocessing time** (broadcast, flat_idx calculation, and other Python-side operations)
2. **Data preparation time** (clone, contiguous, dtype conversions, etc.)
3. **Kernel execution time** (pure Triton kernel portion)
4. **Post-processing time** (dtype back-conversion, etc.)

Record results as `profiling_breakdown`, format:
```
profiling_breakdown = {
    "index_prep_ms": 0.05,
    "data_prep_ms": 0.08,
    "kernel_ms": 0.01,
    "postprocess_ms": 0.02,
    "total_triton_ms": 0.16,
    "pytorch_baseline_ms": 0.02,
    "bottleneck": "data_prep"  # The phase with the largest proportion
}
```

This profiling result will be passed to the proposer in Step 3.4, enabling it to precisely optimize the bottleneck.

**Step 3.3b: Hypothesis-driven Diagnosis (every iteration after the first, and before the first when profiling shows no obvious wrapper bottleneck)** ⭐

Do **not** ask the proposer (MCP or yourself) for "a faster version" on a hunch. Establish why the kernel is slow first. Full protocol, mechanism classes and the case table: `references/gfx1201/diagnostic-protocol.md` (the protocol itself is platform independent; the hardware-specific experiments assume gfx1201).

1. **Observation**: one sentence (what, how much, which shapes), from Step 3.1 / 3.3 data.
2. **Competing explanations**: at least 2, from different mechanism classes (cache residency, launch heuristic / tile choice, layout contract, stage serialisation, VGPR / occupancy, wrapper overhead, measurement noise, ...).
3. **Predictions**: for each, one observable the others do not predict.
4. **Cheapest discriminating experiment** (minutes, not a rewrite). Diagnostic variants may produce wrong values and **must not** be benchmarked as candidates or enter `best_version`. Typical choices:
   - no-loads kernel / no-compute kernel / loads-only (ceiling probes);
   - single weight copy vs multiple copies (cache residency);
   - bare kernel launch vs full wrapper (host overhead);
   - tile sweep over (M, N, K) (launch heuristic);
   - on gfx1201: `KSTG in {0,3,7}` and row-pitch padding (channel aliasing; search, never a fixed rule);
   - VGPR count from the compiled ISA (occupancy).
5. **Verdict**: keep / reject each hypothesis; write rejected ones to the log with the scope of refutation.
6. **Stop rule**: if all hypotheses are refuted and every variant is neutral or slower, log `negative_result` and go to PHASE 4 instead of burning the remaining iterations.

Record in the optimization log, and pass in Step 3.4:
```
diagnosis = {
  "observation": "...",
  "hypotheses": [{"id": "H1", "explanation": "...", "predicts": "...", "status": "kept|rejected", "evidence": "numbers"}],
  "experiment": "...",
  "action": "the one change to try"
}
```
The change requested from the proposer (MCP or local) in Step 3.5 must follow from `diagnosis.action`.

**Step 3.4: Build Optimization Context Summary** ⭐

Before asking for a candidate, you must build a structured optimization context summary. With `PROPOSER=mcp` it is passed via the `func_desc` parameter; with `PROPOSER=local` it is the written input of Step 3.5L (and goes into the log).
This is a critical step to ensure the proposer understands the current optimization state.

Summary format:

```
func_desc content template:

"Operator: {op_name}
Function: {brief description of operator function}

== Current Optimization State ==
Iteration: #{N} (max {max_iterations})
Current speedup: {current_speedup}x
Target speedup: {target_speedup}x
Best historical speedup: {best_version_speedup}x

== Triton Compatibility Constraints ==
{dtype_constraints content, e.g.: bf16 doesn't support atomic_add, needs upcast to float32}

== Profiling Analysis (if available) ==
| Phase | Time (ms) | Proportion |
|-------|-----------|------------|
| Index Prep | {x}ms | {y}% |
| Data Prep | {x}ms | {y}% |
| Kernel Exec | {x}ms | {y}% |
| Post-process | {x}ms | {y}% |
Bottleneck: {bottleneck}

== Benchmark Details ==
| Input Size | PyTorch (ms) | Triton (ms) | Speedup |
|------------|-------------|-------------|---------|
| {size_1}   | {torch_ms}  | {triton_ms} | {spd}x  |
| ...        | ...         | ...         | ...     |

== Optimization History ==
{Iterate through optimization_log list, listing each entry:}
- Iter {i}: {action}, Result: {status}, Speedup: {speedup}x
- Iter {j}: {action}, Result: rolled_back (correctness failure)
- ...

== Bottleneck Analysis ==
{Analyze based on benchmark and profiling data: whether bottleneck is in wrapper or kernel, compute-bound or memory-bound, etc.}

== Diagnosis (Step 3.3b) ==
Observation: {diagnosis.observation}
Hypotheses (kept / rejected with evidence): {H1 ... Hn}
Requested change: {diagnosis.action}
Do not retry rejected hypotheses: {list}

== Platform (AMD only, omit otherwise) ==
Arch: {GFX_ARCH}, ROCm {version}, torch {version}, triton {version}
Measurement: cache_mode={cold|hot|rotated}, working_set={MB} MB, baseline_health={ok|suspect|unhealthy}
Warm-start (Step 3.0, measured on R9700, ROCm {toolchain}; hints only): best impl {family} {best_ms} ms, Triton {triton_ms} ms, triton/best {ratio}
Roofline: floor {t_floor} ms, current {t_cur} ms
Platform constraints (gfx1201, tagged [measured] in references/gfx1201/hardware-and-triton-rules.md):
- No async global->LDS copy: LDS staging with a barrier per K chunk serialises the weight stream on skinny-M shapes; try direct register loads with many K steps in flight
- amdgpu_num_vgpr / waves_per_eu are ignored: check VGPR in the ISA
- K-stagger (k0 = (pid_n * KSTG) % nk) and pitch padding are search candidates, not rules
- Avoid fp32 atomic epilogues on large outputs; avoid MIOpen as a reference
- fp8 / int8 WMMA paths only on gfx1201, not gfx1100

== Optimization Constraints (Important!) ==
- Do not significantly increase kernel complexity or parameter count
- If bottleneck is in wrapper rather than kernel, focus on optimizing wrapper logic (reduce clone/contiguous/dtype conversions)
- Must follow the Triton compatibility constraints above, do not use unsupported dtype + atomic combinations
- Optimized code must maintain the same wrapper interface (input/output signatures unchanged)"
```

**Step 3.5: Get a Candidate (route by `PROPOSER`)**

- `PROPOSER=mcp` → Step 3.5M below. If the call fails (error, timeout, empty code) twice in a row, **switch to `local` for the rest of the run**, log `{"proposer_switch": "mcp->local", "reason": ...}`, and continue; do not stop the optimization because the service is down.
- `PROPOSER=local` → Step 3.5L.

**Step 3.5L: Local proposer protocol**

Inputs are the same as for MCP: the current `safe_version_code`, the Step 3.4 context summary (including `diagnosis` and, on AMD, the platform section), and `check_result` when fixing.

1. **One hypothesis, one change per iteration.** Take `diagnosis.action` and implement exactly that. Several changes at once make the measured effect unattributable and break the rejected-hypothesis log.
2. **Parameter sweeps are run, not guessed.** If the action is a choice among values (`num_warps`, tile sizes, `KSTG`, pitch padding, `BLOCK`), write a small script that benchmarks the candidates with `scripts/amd_bench.py` (or the project's benchmark under the Step 1.2c rules) and take the measured best. A model's guess at the best value is not a result.
3. **Respect the contract**: keep the wrapper signature, output dtype/shape and the public names; do not touch the test or benchmark files. Record `sha256` of both before the iteration and refuse acceptance if either changed.
4. **Use the platform knowledge, with its tags**: on `amd-gfx1201` consult `references/gfx1201/hardware-and-triton-rules.md`; treat `[measured]` items as evidence and `[mechanism]` items as hypotheses to test, not rules. Do not re-propose anything listed under "Do not retry rejected hypotheses". On other AMD parts apply only the generic rules of `benchmark-protocol.md`.
5. **Layout and regime**: for GEMM-like operators benchmark every layout the operator receives (row-major `[K,N]` and the transposed view of an `[N,K]` weight) and pick configs by regime (decode / mid-M / prefill) with the tile count vs the CU count in mind; see `references/gfx1201/hardware-and-triton-rules.md` section 7b. Try env knobs (`TRITON_HIP_USE_*`) in a separate process and guard against compile failures.
6. **Write down the prediction**: `predicted_effect` (e.g. "decode shapes -20%, prefill unchanged") before running anything. After Step 3.8 compare with the measurement and log both; large misses are evidence that the diagnosis was wrong, so go back to Step 3.3b.
7. Save the candidate as `$OUTPUT_DIR/iterations/triton_iter_{N}_candidate.py`; it is **not** yet accepted. Continue with Step 3.6.
8. If no change follows from the diagnosis (stop rule of Step 3.3b, or no hypothesis left), do not invent one: log `negative_result` and go to PHASE 4.

**Step 3.5M: Call MCP to Get Optimized Code**

Call MCP tool to get optimized code:

```
Use MCP tool: mcp__kernelgen-mcp__optimize_kernel

Parameters:
- kernel_name: Operator name (required, extracted from filename or directory name, e.g., "relu", "softmax")
- triton_code: Complete code of current safe_version (required)
- func_desc: Optimization context summary built in Step 3.4 (required, including current state, benchmark data, optimization history, constraints)
- device: Target chip type (optional; **the server parameter is `device`, not `gpu`**: the tool schema has `additionalProperties: false` and a call with `gpu=...` is rejected with "Unexpected keyword argument" - verified 2026-12-07), supports:
  - "nvidia" - NVIDIA GPU
  - "haiguang" - Haiguang DCU
  - "moore" - Moore Threads
  - "tianshu" - Tianshu Zhixin
  - "huawei" - Huawei Ascend
  - Server-side list (verified 2026-12-07): nvidia, moore, huawei, haiguang, tianshu, muxi, pingtouge, enflame, sunrise, qingwei.
  - AMD: **`device="amd"` is rejected** (`芯片不可用: 'amd'`). On `PLATFORM` starting with `amd`, **omit `device`** and rely on the `== Platform ==` section of `func_desc`. Do not use `autotune_kernel`: it runs and verifies on the server's own devices, which do not include AMD.
  - Treat a reply as a failure (not an improvement) when any of: the call errors or times out (the upstream gateway returned `504` after ~132 s in most calls on 2026-12-07); `triton_code` is null/empty even though `success` is `true` (seen when the server's 8192-token output cap was consumed, `usage.output_tokens == 8192`); the code does not import / keep the wrapper signature. Retry at most twice with a pause, then continue the loop with a locally derived change (Step 3.3b `diagnosis.action`) or stop and report the MCP as unavailable. Never loop on retries.

Returns:
- triton_code: Fully optimized Triton code
```

The MCP server will, based on the provided context:
1. Understand current optimization progress and historical attempts, avoiding repetition of failed strategies
2. Analyze performance bottlenecks based on benchmark and profiling data
3. Generate targeted optimization code

**Step 3.6: Candidate Usability Check (MCP or local)** ⭐

Before writing to file, **must first check if the proposed code is usable** (for `local`, also confirm the test and benchmark files are byte-identical to the recorded `sha256`):

1. **Basic syntax check**: Is the code valid Python? Does it contain complete kernel and wrapper functions?
2. **Complexity check**: Compared to the original code, if the new code's kernel parameter count increases more than 3x, or line count increases more than 5x, consider it over-complex and skip this iteration
3. **Interface compatibility check**: Is the wrapper function's input/output signature consistent with the original version?
4. **Known defect check**: Does it reference undefined variables? Does it use operations marked as unsupported in dtype_constraints?

Additional checks when `PLATFORM` starts with `amd`:
- Must run on the **installed Triton** (FlagTree amd 3.6 here). `@triton.autotune` kernels whose wrapper passes a derived `constexpr` (e.g. `BLOCK=triton.next_power_of_2(H)`) raised `TypeError: got multiple values for keyword argument 'BLOCK'` on FlagTree `0.7.0+amd3.6` for every non-power-of-two `H`, while the same code ran on upstream ROCm Triton 3.6.0. Root cause: FlagTree's AABS (auto-adjust block sizes, on by default) copies a caller-supplied `BLOCK` into the chosen config when `BLOCK > H`, so `Autotuner.run` passes it twice; still present in FlagTree `main` as of 2026-12-07 (fix + issue drafted in `my_own_documents/flagtree-aabs-user-constexpr-fix/`). Workaround until fixed: `export FLAGTREE_AABS=0`. Run the correctness oracle on non-power-of-two and odd sizes (e.g. H=2880, 3000; M=33) and count an exception as a failure.
- `num_stages` configs added to a kernel without a K loop do nothing; do not count them as an optimization.

If the check fails:
- Log entry: `{"iteration": N, "action": "MCP returned unusable code: {reason}", "status": "skipped"}`
- **Do not write to file**, proceed directly to next iteration (if remaining iterations available)
- In the next proposal (MCP: in `func_desc`; local: in the log and `diagnosis`), explain why the previous iteration was skipped, so the same mistake is not repeated

**Step 3.7: Apply Optimized Code**

Write the proposed `triton_code` (from MCP, or the local candidate file) to the `*_triton.py` file.
Also back up the pre-optimization `safe_version_code` (memory + file).

**Step 3.8: Verify Correctness**
```bash
cd <operator_path> && ${PYTHON_CMD} -m pytest test_*.py -v 2>&1
```

Handle results by branch:

**Case A: Tests Pass**
- Log optimization: `{"iteration": N, "action": "optimization", "proposer": "mcp|local", "predicted_effect": null, "correctness": true, "speedup": null, "status": "pending_benchmark"}`
- Update `safe_version_code` to current code
- Back up file to `$OUTPUT_DIR/iterations/triton_iter_{N}_safe.py`
- → Return to Step 3.1 to run benchmark and fill in speedup data

**Case B: Tests Fail → Fix (max 2 fix attempts)**

Do not roll back immediately! Try fixing it first. `PROPOSER=local`: read the failure, fix the kernel/wrapper (never the tests), re-run this step; the fix counts toward the 2 attempts. `PROPOSER=mcp`:

```
Use MCP tool: mcp__kernelgen-mcp__optimize_kernel

Parameters:
- kernel_name: Operator name
- triton_code: Current failing code (not the rolled-back code)
- func_desc: Optimization context summary + additional note:
  "Note: The last optimization caused correctness failure. Please fix correctness while maintaining performance optimizations.
   Triton compatibility constraints: {dtype_constraints}
   Error type: {key info extracted from error message, e.g., 'bf16 doesn't support atomic_add'}"
- check_result: {
    "success": false,
    "error": "Error stack trace from pytest output",
    "test_case": "Name and parameters of the failed test case"
  }

Returns:
- triton_code: Fixed Triton code
```

After fix, run correctness tests again:
- Fix successful (tests pass) → log status="fixed_then_applied", update `safe_version_code`, return to Step 3.1
- Fix failed (both fix attempts failed) → **Roll back** to `safe_version_code` (restore from backup file), log status="rolled_back", proceed to next iteration

---

### PHASE 4: Generate Report

**Step 4.1: Generate Final Report** `final_report.md`

```markdown
# Triton Kernel Optimization Report (proposer: MCP / local / mixed)

## Summary
| Metric | Value |
|--------|-------|
| Operator | {op_name} |
| Initial Speedup | {initial}x |
| Final Speedup | {final}x |
| Best Speedup | {best_version_speedup}x |
| Total Iterations | {N} |
| Status | {SUCCESS/PARTIAL/FAILED} |

## Optimization History
| Iter | Action | Correctness | Speedup | Status |
|------|--------|-------------|---------|--------|
| 1    | {desc}  | PASS        | 1.05x   | applied |
| 2    | {desc}  | FAIL→FIX    | 1.12x   | fixed_then_applied |
| 3    | {desc}  | FAIL        | -       | rolled_back |
| ...  | ...    | ...         | ...     | ... |

## Performance Comparison (Best Version)
| Input Size | PyTorch (ms) | Triton (ms) | Speedup |
|------------|--------------|-------------|---------|
...

## Profiling Breakdown (if available)
| Phase | Time (ms) | Percentage |
|-------|-----------|------------|
| Index Prep | ... | ...% |
| Data Prep | ... | ...% |
| Kernel | ... | ...% |
| Postprocess | ... | ...% |
```

**Step 4.2: Output Summary**
```
============================================================
OPTIMIZATION COMPLETE
============================================================
Operator: {op_name}
Status: {SUCCESS | PARTIAL | FAILED}
Initial → Final Speedup: {initial}x → {final}x
Output Directory: {OUTPUT_DIR}
============================================================
```

---

## MCP Tool Reference

### mcp__kernelgen-mcp__optimize_kernel

Optimize Triton kernel code. Can be used for performance optimization or error fixing.

**Input Parameters:**
```json
{
  "kernel_name": "Operator name, e.g., relu, softmax, add, etc.",
  "triton_code": "Complete code of the current Triton implementation",
  "func_desc": "Operator function description + optimization context summary (strongly recommended, see below)",
  "check_result": {
    "success": false,
    "error": "Error message (optional, for fix mode)"
  },
  "device": "Target chip type (optional; omit on AMD)"
}
```

**Returns:**
```json
{
  "triton_code": "Optimized/fixed complete Triton code"
}
```

**Usage Scenarios:**
1. **Performance optimization**: Provide `kernel_name`, `triton_code`, `func_desc` (with optimization context summary)
2. **Error fixing**: Additionally provide `check_result` containing error information
3. **Fix after optimization**: Provide both `check_result` (correctness error) and `func_desc` (with optimization context), letting MCP fix correctness while maintaining performance optimizations

**About Passing Optimization Context via func_desc (Important):**

In the PHASE 3 optimization loop, `func_desc` is not just an operator function description — it should also include the complete optimization context summary.
This enables MCP to:
- Understand current optimization progress, avoiding repetition of failed strategies
- Locate performance bottlenecks based on benchmark and profiling data
- Follow Triton compatibility constraints, avoiding generation of incompatible code
- Make better decisions based on optimization history

See PHASE 3 Step 3.4 for the detailed format.

---

## Error Handling

If the MCP service is unavailable, unreachable, or does not support the platform: this is **not** an error. Select `PROPOSER=local` (Step 0.-1) or switch to it (Step 3.5) and continue; the report states which proposer produced each iteration. Abort with `FAILED_MCP` only when the user explicitly asked for `--proposer=mcp` and the service cannot produce any usable candidate.

---

## Exit Codes

| Code | Meaning |
|------|---------|
| SUCCESS | Target speedup achieved |
| PARTIAL | Correctness passed, speedup improved but did not reach target |
| FAILED_CORRECTNESS | Still cannot pass tests after 3 iterations |
| FAILED_MCP | `--proposer=mcp` was requested explicitly and the service produced no usable candidate |
| NO_TEST | Test file missing |
