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

# AMD gfx1201 (R9700): what the skill produced, reproducible

This directory holds the evidence behind `kernelgen-mcp/references/gfx1201/`. It is not installed with the skill and the skill does not read it. `RESULTS.md` has the measured results; one sub-directory per operator has what is needed to re-run them.

One directory per operator. Each operator directory has:
- `<op>_triton_naive_start.py`: the starting kernel (correct, naive) the skill was given;
- `<op>_triton.py`: the kernel the skill delivered (same wrapper signature);
- `<op>_torch.py`: the contract / oracle wrapper used by the tests and the benchmark;
- `test_<op>.py`: the extended correctness tests (independent oracle, odd sizes, ties/degenerate rows, launch check, concurrency/graph checks where relevant);
- `benchmark_<op>.py`: the benchmark that follows `kernelgen-mcp/references/gfx1201/benchmark-protocol.md` (graph-mode device time, rotated inputs, interleaved candidates, strongest baseline).

Run (needs an AMD GPU with ROCm, PyTorch and FlagTree/Triton; pick an idle card first, see `scripts/amd_pick_gpu.py`):
```bash
cd optimization_analysis/amd_gfx1201/softmax
pip install pytest
PYTHONPATH=../../kernelgen-mcp/scripts python -m pytest -q test_softmax.py
KERNELGEN_GRAPH_SLOTS=1024 PYTHONPATH=../../kernelgen-mcp/scripts timeout -s KILL 900 python benchmark_softmax.py
```
To compare the naive start with the delivered kernel, copy `<op>_triton_naive_start.py` over a temporary `<op>_triton.py` and run the benchmark again, or use the paired helpers described in `kernelgen-mcp/references/gfx1201/benchmark-protocol.md`.

Notes
- `KERNELGEN_GRAPH_SLOTS` (softmax, argmax, cumsum) sizes the pool of workspace slots used when these kernels are captured in a CUDA graph (default 64 captured launches per process, then a correct but slower fallback). A benchmark that captures many shapes in one process needs a larger pool, otherwise it measures the fallback. `KERNELGEN_DISABLE_SPIN_KERNELS=1` forces the fallback in softmax and cumsum.
- `amd_bench.py` caps a captured graph at 32 launches and runs a watchdog (see `kernelgen-mcp/references/gfx1201/benchmark-protocol.md` 2c). Run GPU jobs under `timeout -s KILL`.
- Absolute microseconds are specific to the machine; compare ratios against the baseline measured in the same process. Results of the runs: `RESULTS.md`.
