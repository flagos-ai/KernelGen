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
import torch.nn.functional as F

from softmax_triton import softmax_triton

# Extended in PHASE 1 (Step 1.2c item 6): non-power-of-two widths, odd/1 row counts, wide vocab rows,
# structural assertions, large magnitudes, masked (-inf) rows, launch proof. The original pow2-only test is test_softmax.ORIGINAL.py.txt.


def _ref(x):
    return torch.softmax(x.float(), dim=-1)  # independent fp32 reference


def _check(x, y):
    assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.float(), _ref(x).to(x.dtype).float(), atol=1e-6, rtol=2e-2)
    assert (y.float().sum(-1) - 1).abs().max() < 2e-2


@pytest.mark.parametrize("M", [1, 8, 33, 64, 256])
@pytest.mark.parametrize("N", [1, 7, 128, 1000, 1024, 1500, 2880, 3000, 4096, 32000])
def test_softmax(M, N):
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    _check(x, softmax_triton(x))


@pytest.mark.parametrize("M,N", [(1, 152064), (3, 128256), (9, 151936), (2, 50257)])
def test_softmax_vocab_rows(M, N):
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 3
    _check(x, softmax_triton(x))


def test_softmax_large_values_finite():
    x = torch.randn(5, 4096, device="cuda", dtype=torch.bfloat16) * 1e3
    y = softmax_triton(x)
    assert torch.isfinite(y).all()
    assert (y.float().sum(-1) - 1).abs().max() < 2e-2
    x2 = torch.full((3, 3000), 60000.0, device="cuda", dtype=torch.bfloat16)  # all equal, huge: must be uniform, not NaN
    y2 = softmax_triton(x2)
    assert torch.isfinite(y2).all()
    torch.testing.assert_close(y2.float(), torch.full_like(y2.float(), 1 / 3000), rtol=2e-2, atol=0)


def test_softmax_masked_rows():
    # causal-mask style: -inf tail, first element always finite
    M, N = 33, 3000
    x = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    keep = torch.randint(1, N, (M, 1), device="cuda")
    x = x.masked_fill(torch.arange(N, device="cuda")[None] >= keep, float("-inf"))
    y = softmax_triton(x)
    assert torch.isfinite(y).all()
    assert (y[torch.arange(N, device="cuda")[None].expand(M, N) >= keep] == 0).all()
    torch.testing.assert_close(y.float(), _ref(x).to(x.dtype).float(), atol=1e-6, rtol=2e-2)


def test_softmax_shift_invariance():
    x = torch.randn(7, 3000, device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(softmax_triton(x).float(), softmax_triton((x.float() + 100).to(torch.bfloat16)).float(), atol=3e-3, rtol=0.2)


def test_kernel_actually_launched():
    x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
    softmax_triton(x)
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        softmax_triton(x)
        torch.cuda.synchronize()
    names = [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert names, "no GPU kernel recorded"
    assert not any(("cunn_" in n) or ("SoftMax" in n) or ("softmax_warp" in n) for n in names), names  # not a dispatcher fallback to aten
    assert any("softmax" in n.lower() for n in names), names
