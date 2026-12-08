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

"""Extended correctness tests (Step 1.2c item 6). Oracle is independent of the candidate and of torch.argmax:
first index where x == rowmax (computed in fp32 with where/amin over arange). Tie behaviour: FIRST maximal index.
NaN inputs are out of contract (torch propagates NaN as max; the kernel does not) and are not tested."""
import pytest
import torch

from argmax_torch import argmax_torch
from argmax_triton import argmax_triton

DT = [torch.bfloat16, torch.float32]


def oracle(x):
    xf = x.float()
    n = xf.shape[-1]
    mx = xf.amax(-1, keepdim=True)
    ar = torch.arange(n, device=x.device)
    return torch.where(xf == mx, ar, torch.full_like(ar, n)).amin(-1)


def check(x):
    y = argmax_triton(x)
    assert y.shape == x.shape[:-1] and y.dtype == torch.int64 and y.device == x.device
    assert (y >= 0).all() and (y < x.shape[-1]).all()
    assert torch.equal(y, oracle(x))
    return y


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("M", [1, 7, 33, 64])
@pytest.mark.parametrize("N", [1000, 4097, 32000, 32001, 128256, 151936])
def test_random(M, N, dt):
    x = torch.randn(M, N, device="cuda", dtype=dt)
    y = check(x)
    # contract baseline agrees on the VALUE at the returned index (torch may break ties differently for bf16 on some builds)
    assert torch.equal(x.gather(-1, y[:, None]), x.gather(-1, argmax_torch(x)[:, None]))


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("N", [1025, 4096, 32001, 151936])
def test_many_ties(N, dt):
    x = torch.randint(0, 3, (9, N), device="cuda").to(dt)       # almost every row has hundreds of maxima
    check(x)


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("pos", [0, 1, 1023, 1024, 4095, 4096, 8191, 8192, 32767, 32768, 99999, 151935])
def test_max_position_and_duplicates(pos, dt):
    N = 151936
    x = torch.randn(4, N, device="cuda", dtype=dt).clamp(-3, 3)
    x[:, pos] = 5
    x[1, N - 1] = 5          # duplicate max later in the row -> first (pos) must win unless pos is later
    x[2, 0] = 5              # duplicate max earlier -> index 0 must win
    y = check(x)
    assert y[0] == pos and y[1] == pos and y[2] == 0


@pytest.mark.parametrize("dt", DT)
def test_degenerate_rows(dt):
    N = 33333
    x = torch.zeros(5, N, device="cuda", dtype=dt)                       # all equal -> 0
    x[1] = -float("inf")                                                 # all -inf -> 0 (as torch)
    x[2] = -float("inf"); x[2, 777] = -1.0
    x[3] = -1.0; x[3, N - 1] = -0.5
    x[4] = -1e30 if dt == torch.float32 else -3e38
    y = check(x)
    assert y.tolist() == [0, 0, 777, N - 1, 0]


@pytest.mark.parametrize("dt", DT)
def test_large_magnitude(dt):
    x = torch.randn(8, 50001, device="cuda", dtype=dt) * (1e30 if dt == torch.float32 else 1e37)
    check(x)


def test_nd_and_noncontiguous():
    x = torch.randn(2, 3, 5000, device="cuda", dtype=torch.bfloat16)
    y = argmax_triton(x)
    assert y.shape == (2, 3)
    assert torch.equal(y, oracle(x))
    xs = torch.randn(6, 9000, device="cuda", dtype=torch.float32)[:, ::2]      # non-contiguous view
    assert torch.equal(argmax_triton(xs), oracle(xs))
