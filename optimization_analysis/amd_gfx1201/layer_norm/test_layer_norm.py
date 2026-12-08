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

from layer_norm_triton import layer_norm_triton

# Extended in PHASE 1 (Step 1.2c item 6): non-power-of-two hidden sizes (2880, 3000, 5120), odd/1 row counts, structural assertions,
# large offsets / magnitudes (variance stability), constant rows, other eps, launch proof. Original: test_layer_norm.ORIGINAL.py.txt


def _ref(x, w, b, eps=1e-5):
    return F.layer_norm(x.float(), (x.shape[-1],), w.float(), b.float(), eps)  # independent fp32 reference


def _check(x, w, b, eps=1e-5):
    y = layer_norm_triton(x, w, b, eps) if eps != 1e-5 else layer_norm_triton(x, w, b)
    assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.float(), _ref(x, w, b, eps).to(x.dtype).float(), atol=2e-2, rtol=2e-2)
    return y


@pytest.mark.parametrize("M", [1, 8, 33, 64, 256])
@pytest.mark.parametrize("H", [1, 7, 128, 1000, 1024, 2048, 2880, 3000, 4096, 5120, 8192])
def test_layer_norm(M, H):
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    _check(x, w, b)


@pytest.mark.parametrize("M,H", [(3, 12288), (2, 16384), (5, 6000)])
def test_layer_norm_wide(M, H):
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    _check(x, w, b)


@pytest.mark.parametrize("eps", [1e-6, 1e-5, 1e-3])
def test_layer_norm_eps(eps):
    x = torch.randn(9, 2880, device="cuda", dtype=torch.bfloat16)
    w = torch.rand(2880, device="cuda", dtype=torch.bfloat16) + 0.5
    b = torch.randn(2880, device="cuda", dtype=torch.bfloat16)
    _check(x, w, b, eps)


def test_layer_norm_large_offset_and_scale():
    # a large common offset stresses variance computation (E[x^2]-mean^2 would cancel); a large scale stresses overflow
    for off, sc in [(100.0, 1.0), (1000.0, 3.0), (0.0, 1e3)]:
        x = (torch.randn(5, 4096, device="cuda", dtype=torch.float32) * sc + off).to(torch.bfloat16)
        w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
        y = layer_norm_triton(x, w, b)
        assert torch.isfinite(y).all()
        torch.testing.assert_close(y.float(), _ref(x, w, b).to(torch.bfloat16).float(), atol=6e-2, rtol=6e-2)


def test_layer_norm_constant_rows():
    x = torch.full((4, 3000), 3.5, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3000, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(3000, device="cuda", dtype=torch.bfloat16)
    y = layer_norm_triton(x, w, b)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y.float(), b.float()[None].expand(4, -1), atol=1e-2, rtol=1e-2)  # var=0 -> output is the bias


def test_layer_norm_affine_identity():
    x = torch.randn(6, 2880, device="cuda", dtype=torch.bfloat16)
    y = layer_norm_triton(x, torch.ones(2880, device="cuda", dtype=torch.bfloat16), torch.zeros(2880, device="cuda", dtype=torch.bfloat16))
    assert y.float().mean(-1).abs().max() < 2e-2 and (y.float().var(-1, unbiased=False) - 1).abs().max() < 3e-2


def test_kernel_actually_launched():
    x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    layer_norm_triton(x, w, b)
    torch.cuda.synchronize()
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        layer_norm_triton(x, w, b)
        torch.cuda.synchronize()
    names = [e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert names, "no GPU kernel recorded"
    assert not any(("vectorized_layer_norm" in n) or ("LayerNorm" in n) for n in names), names  # not a fallback to aten
    assert any("layer_norm" in n.lower() for n in names), names
