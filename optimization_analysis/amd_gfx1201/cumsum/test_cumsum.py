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

"""Extended correctness tests (Step 1.2c item 6). Oracle: fp64 cumsum of the (exactly upcast) input, independent of the candidate and of torch.cumsum.
Tolerance model: |y - ref| <= RT*|ref| + AT*cumabs, where cumabs = cumsum(|x|) in fp64 (scale of the accumulated magnitude).
  out dtype bf16: RT = 2^-8 (output rounding), AT = 2e-6 (fp32 accumulation error);  fp32: RT = 1e-6, AT = 2e-6.
A bf16 accumulator (the bug this guards against) gives errors >> 1e-2*cumabs at N >= 4096 and fails."""
import pytest
import torch

from cumsum_torch import cumsum_torch
from cumsum_triton import cumsum_triton

DT = [torch.bfloat16, torch.float32]


def check(x, name=""):
    y = cumsum_triton(x)
    assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
    assert torch.isfinite(y).all()
    xd = x.double()
    ref = xd.cumsum(-1)
    cabs = xd.abs().cumsum(-1)
    rt, at = (2.0 ** -8, 2e-6) if x.dtype == torch.bfloat16 else (1e-6, 2e-6)
    err = (y.double() - ref).abs()
    bound = rt * ref.abs() + at * cabs + 1e-30
    assert (err <= bound).all(), f"{name}: max err/bound {(err / bound).max().item():.3f}"
    return y


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("M", [1, 7, 33, 64])
@pytest.mark.parametrize("N", [1000, 4097, 32000, 32001, 128256, 151936])
def test_random(M, N, dt):
    check(torch.randn(M, N, device="cuda", dtype=dt))


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("N", [1, 2, 31, 1023, 1024, 1025, 2048, 65536 + 3])
def test_small_and_boundary(N, dt):
    check(torch.randn(5, N, device="cuda", dtype=dt))


@pytest.mark.parametrize("dt", DT)
def test_probabilities_topp_style(dt):
    p = torch.softmax(torch.randn(16, 151936, device="cuda") * 3, dim=-1).to(dt)
    y = check(p)
    # cumulative mass must end near 1 (fp32 accumulation; bf16 output has 2^-8 granularity)
    assert (y[:, -1].float() - 1).abs().max() < (1e-2 if dt == torch.bfloat16 else 1e-3)


@pytest.mark.parametrize("dt", DT)
def test_large_magnitude_accumulation(dt):
    # all-positive, large offset: cumulative sum reaches ~1e7 where a bf16 accumulator is off by whole percent
    x = (torch.rand(4, 100003, device="cuda") * 200 + 50).to(dt)
    check(x, "positive-offset")
    x = (torch.randn(4, 100003, device="cuda") * 1e4).to(dt)
    check(x, "large-random")


@pytest.mark.parametrize("dt", DT)
def test_ones_exact_counts(dt):
    x = torch.ones(3, 3000, device="cuda", dtype=dt)
    y = cumsum_triton(x)
    ref = torch.arange(1, 3001, device="cuda", dtype=torch.float32)
    # bf16 can represent integers exactly only up to 256: compare against the correctly rounded fp32 count
    assert torch.equal(y, ref.to(dt).expand(3, -1))


def test_nd_noncontiguous_and_vs_torch():
    x = torch.randn(2, 3, 5000, device="cuda", dtype=torch.float32)
    y = cumsum_triton(x)
    assert y.shape == x.shape
    torch.testing.assert_close(y, cumsum_torch(x), atol=1e-2, rtol=1e-4)
    xs = torch.randn(6, 9000, device="cuda", dtype=torch.float32)[:, ::2]
    check(xs)
