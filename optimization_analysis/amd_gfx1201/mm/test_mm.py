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

import pytest
import torch

from mm_torch import mm_torch
from mm_triton import mm_triton


def _check(a, b):
    c = mm_triton(a, b)
    assert c.shape == (a.shape[0], b.shape[1]) and c.dtype == a.dtype and c.device == a.device
    assert torch.isfinite(c).all()
    ref = a.float() @ b.float()                       # independent fp32 reference
    err = (c.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)
    assert err < 2e-2, f"normalised max error {err.item():.4f}"
    # the library baseline must agree with the same reference too (guards a broken baseline)
    assert ((mm_torch(a, b).float() - ref).abs().max() / ref.abs().max().clamp_min(1e-6)) < 2e-2


@pytest.mark.parametrize("M,N,K", [(128, 128, 128), (256, 512, 256), (512, 512, 1024), (1024, 1024, 1024),
                                   (1, 4096, 4096), (8, 6144, 4096), (33, 2880, 3000), (7, 5120, 2880),
                                   (64, 4096, 14336), (100, 100, 100), (2048, 2880, 4096)])
def test_mm_row_major(M, N, K):
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
    _check(a, b)


@pytest.mark.parametrize("M,N,K", [(1, 4096, 4096), (8, 6144, 4096), (33, 2880, 3000), (256, 5120, 2880), (2048, 4096, 4096)])
def test_mm_transposed_weight_view(M, N, K):
    # F.linear storage: w is [N, K]; the operator receives the transposed view w.t() with strides (1, K)
    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    _check(a, w.t())


def test_mm_large_values_finite():
    a = torch.randn(64, 4096, device="cuda", dtype=torch.bfloat16) * 50
    b = torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16) * 50
    assert torch.isfinite(mm_triton(a, b)).all()
