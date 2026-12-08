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

# gfx1201 warm-start summary (generated, do not edit)

Source: amd_radeon_kernels @ eb4f8cc3d, R9700, toolchain per op (ROCm 7.14 / torch 2.14).

`tri/best` = best measured Triton time / best measured time of any implementation (1.00 = Triton is the best).

| operator | shapes | Triton measured | Triton best in | median tri/best | max tri/best | best impl family |
|---|---|---|---|---|---|---|
| add_rms_norm | 20 | 20 | 20 | 1.0 | 1.0 | triton/triton |
| attention | 6 | 0 | 0 | - | - | hip/native |
| causal_conv1d | 5 | 5 | 0 | 2.711 | 4.109 | hip/native |
| fused_moe | 30 | 12 | 0 | 1.118 | 5.962 | hip/native |
| fused_moe_gemm | 9 | 0 | 0 | - | - | hip/native |
| gated_delta_rule | 11 | 6 | 2 | 1.004 | 1.395 | hip/native, triton/triton |
| gated_rms_norm | 10 | 10 | 7 | 1.0 | 1.108 | hip/native, triton/triton |
| gemm | 33 | 33 | 3 | 1.235 | 1.838 | hip/native, triton/triton |
| gemm_quant | 27 | 16 | 0 | 5.74 | 25.141 | hip/native |
| l2norm | 5 | 5 | 2 | 1.385 | 4.74 | hip/native, triton/triton |
| moe_dispatch_index | 15 | 0 | 0 | - | - | hip/native |
| moe_fused_gate | 5 | 0 | 0 | - | - | hip/native |
| moe_sigmoid_gate | 5 | 0 | 0 | - | - | hip/native |
| moe_topk | 20 | 20 | 5 | 1.619 | 4.692 | hip/native, triton/triton |
| mrope_fused | 10 | 0 | 0 | - | - | hip/native |
| paged_decode_attention | 6 | 6 | 0 | 1.179 | 1.431 | hip/native |
| per_token_group_quant_int8 | 10 | 0 | 0 | - | - | hip/native |
| rms_norm | 20 | 20 | 20 | 1.0 | 1.0 | triton/triton |
| rope | 15 | 15 | 0 | 2.943 | 6.151 | hip/native |
| sage_attention | 5 | 0 | 0 | - | - | hip/native |
| sample | 18 | 9 | 0 | 5.284 | 23.635 | hip/native |
| silu_and_mul | 15 | 15 | 7 | 1.01 | 4.338 | hip/native, triton/triton |
| ssd_chunk_scan | 4 | 0 | 0 | - | - | hip/native |
| ssd_chunk_scan_varlen | 4 | 0 | 0 | - | - | hip/native |
| ssd_update | 4 | 0 | 0 | - | - | hip/native |
| store_kv | 20 | 0 | 0 | - | - | hip/native |
| swiglu_oai | 5 | 5 | 5 | 1.0 | 1.0 | triton/triton |
| w8a8_block_int8 | 12 | 0 | 0 | - | - | hip/native |

Skipped (tuning-parameter tables, no implementation comparison): conv3d, dense_gemv_fp8_g32, dense_prefill_gemm_w8a8, moe_decode_mxfp4_gptoss_dispatch
