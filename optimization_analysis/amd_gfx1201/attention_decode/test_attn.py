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

import math

import pytest
import torch

from attn_torch import attn_torch
from attn_triton import attn_triton


def ref(q, k, v):                         # independent fp32 reference (explicit softmax, no SDPA)
    B, Hq, D = q.shape
    Hkv = k.shape[1]
    kk = k.float().repeat_interleave(Hq // Hkv, dim=1)
    vv = v.float().repeat_interleave(Hq // Hkv, dim=1)
    s = torch.einsum("bhd,bhsd->bhs", q.float(), kk) / math.sqrt(D)
    return torch.einsum("bhs,bhsd->bhd", torch.softmax(s, dim=-1), vv)


def _check(q, k, v):
    o = attn_triton(q, k, v)
    assert o.shape == q.shape and o.dtype == q.dtype and o.device == q.device
    assert torch.isfinite(o).all()
    r = ref(q, k, v)
    err = (o.float() - r).abs().max() / r.abs().max().clamp_min(1e-6)
    assert err < 3e-2, f"normalised max error {err.item():.4f}"
    err0 = (attn_torch(q, k, v).float() - r).abs().max() / r.abs().max().clamp_min(1e-6)   # the baseline must agree with the same reference
    assert err0 < 3e-2


@pytest.mark.parametrize("B,Hq,Hkv,S,D", [(1, 32, 8, 1024, 128), (2, 32, 8, 2048, 128), (4, 16, 16, 512, 64), (1, 32, 8, 4096, 128),
                                          (3, 32, 8, 1000, 128), (1, 32, 8, 4097, 128), (2, 64, 8, 63, 64), (1, 32, 8, 1, 128),
                                          (5, 8, 8, 777, 128), (2, 32, 4, 1500, 128), (1, 64, 8, 8192, 64),
                                          (1, 32, 8, 600, 128), (1, 32, 4, 3000, 128), (1, 24, 8, 9000, 128), (1, 32, 2, 8192, 128), (8, 64, 8, 1024, 64),
                                          (1, 32, 8, 65, 128), (1, 32, 8, 129, 128), (1, 32, 8, 32768, 128)])   # split-rule shapes (2026-12-08): few rows, odd S, G = 3 and 16
def test_attn(B, Hq, Hkv, S, D):
    q = torch.randn(B, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.bfloat16)
    _check(q, k, v)


@pytest.mark.parametrize("B,Hq,Hkv,S,D", [(2, 32, 8, 1000, 128), (1, 32, 8, 4096, 128)])
def test_attn_vllm_style_strided_kv(B, Hq, Hkv, S, D):
    # cache stored [B, S, Hkv, D]; the operator receives the [B, Hkv, S, D] view (strides differ)
    q = torch.randn(B, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    v = torch.randn(B, S, Hkv, D, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    _check(q, k, v)


def test_attn_large_logits_stable():
    q = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16) * 8
    k = torch.randn(2, 8, 2048, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 8, 2048, 128, device="cuda", dtype=torch.bfloat16)
    _check(q, k, v)
