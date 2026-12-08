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

# KernelGen MCP `optimize_kernel` (Step 3.5M): what could and could not be validated, 2026-12-07


Client: `tools/kernelgen_mcp_client.py` of the KernelGen repository (not installed with the skill) (Streamable HTTP; token only through the environment, never stored). The kernel sent was the plain rms_norm test kernel and a short operator description; nothing else (no paths, hosts or accounts).

## Verified facts about the service

| item | result |
|---|---|
| transport | `https://kernelgen.flagos.io/sse` accepts only POST/DELETE (GET -> 405): it is **Streamable HTTP**, not legacy SSE. A legacy SSE client gets 405. The documented `claude mcp add --transport sse` was not tried in Claude Code itself; only the script client was used |
| tools | `generate_kernel`, `optimize_kernel`, `specialize_kernel`, `autotune_kernel` |
| `optimize_kernel` | "single optimization pass, no verification, no iteration"; parameters `kernel_name, triton_code, func_desc, arg_names, arg_type, arg_descs, output_arg_desc, check_result, device`; `additionalProperties: false` |
| `gpu=` parameter | **rejected** (`Unexpected keyword argument`): the skill's old `gpu` name was wrong |
| `device="amd"` | **rejected**: `芯片不可用: 'amd'`; available: nvidia, moore, huawei, haiguang, tianshu, muxi, pingtouge, enflame, sunrise, qingwei |
| `autotune_kernel` | runs and verifies on the server's devices (has `gpu_id`); not usable for AMD; not called |

## Call outcomes (same kernel, 18 calls, 2026-12-07 ~10:45-11:35 local)

| variant of `func_desc` | calls | code returned | failures |
|---|---|---|---|
| A: operator description only | A_1..A_5 | 2 (A_2, A_3: the first calls made) | 3 x `504 Gateway Time-out` (upstream `tokenhub` after ~132 s) |
| B: full Platform + Diagnosis sections | B_1..B_5 | 0 | 4 x 504, 1 x `success:true` with `triton_code` null (`output_tokens` = 8192) |
| D: short Platform section + concrete request | D_1..D_3 | 0 | 2 x 504, 1 x `success:true`, no code (8192 tokens) |
| E: concrete request only, no platform text | E_1..E_3 | 0 | 3 x 504 |

Control re-run of A (A_4, A_5) at the end: 2 x 504. **After the first ~10 minutes every call failed regardless of content**, so the differences between variants are confounded with time / server state. Conclusion: **the effect of the new `Platform` / `Diagnosis` sections on `optimize_kernel` output could not be measured**. It is not shown to help, and not shown to hurt (the first hypothesis, that the extra text causes failures, was refuted by control E and by the A re-run).

## What the two returned programs were (A_2, A_3), evaluated on the R9700 (graph mode, rotated inputs, interleaved)

- Both only added `@triton.autotune` over `num_warps in {2,4,8,16}` x `num_stages in {1,2,3}` plus `eviction_policy` hints; the kernel has no K loop, so `num_stages` is inert and `num_warps` is the sweep already done by hand.
- Power-of-two H (4096, 8192): A_2 0.95-1.03x of the input kernel's time (equal to the manual `num_warps=16` variant), A_3 1.00x. No new gain over the local diagnosis.
- **Non-power-of-two H (2880, 3000): both raise `TypeError: ... got multiple values for keyword argument 'BLOCK'` on FlagTree `0.7.0+amd3.6`** (every non-power-of-two H, any call order, fresh process), but run correctly on the upstream ROCm Triton 3.6.0 (`3.6.0+rocm7.2.4`) on the W7900 box. This is a FlagTree autotuner defect with a wrapper-derived `constexpr`, not an error of the MCP output. Worth a FlagTree issue; the skill now tells the oracle to include non-power-of-two sizes (Step 3.6).
- Honest scope: 2 returned programs, one kernel, one part (R9700 for performance).

## What still needs to be done to complete this validation

1. Retry when the service is healthy (the 504s are the upstream model gateway, not the client). Ask the service owner whether the ~130 s gateway limit and the 8192-token output cap are known; a "reasoning" model spending 1.7k of 2.2k tokens on a 40-line kernel suggests long prompts will often hit them.
2. Repeat A / B / E interleaved in time (A B E A B E ...) with >= 5 each, so server state cannot be confounded with the variant.
3. Evaluate every returned kernel with the same correctness oracle and paired benchmark as local candidates (Steps 3.6-3.8), with non-power-of-two sizes included.

