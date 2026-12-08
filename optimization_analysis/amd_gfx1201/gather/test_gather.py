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

"""Extended correctness tests (Step 1.2c item 6). Oracle: bit-exact element copy computed independently (CPU `torch.take_along_dim`-free advanced indexing: x[arange(R)[:,None], idx]), never the candidate.
Contract: index values must lie in [0, V) of their own row; torch.gather raises on negative / out-of-range indices, the kernel's behaviour there is undefined and not tested.
Duplicate, unsorted and dense (idx.shape == x.shape) index tensors are valid."""
import pytest
import torch

from gather_torch import gather_torch
from gather_triton import gather_triton

DT = [torch.bfloat16, torch.float32]


def oracle(x, idx):
    xc, ic = x.cpu(), idx.cpu().long()
    return xc[torch.arange(x.shape[0])[:, None], ic].cuda()


def check(x, idx):
    y = gather_triton(x, idx)
    assert y.shape == idx.shape and y.dtype == x.dtype and y.device == x.device
    assert torch.equal(y, oracle(x, idx))
    return y


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("R,V", [(1, 1000), (7, 32001), (33, 4097), (64, 151936), (3, 128256)])
@pytest.mark.parametrize("K", [1, 5, 20, 50, 129, 256])
def test_topk_style(R, V, K, dt):
    x = torch.randn(R, V, device="cuda", dtype=dt)
    idx = torch.randint(0, V, (R, K), device="cuda")
    check(x, idx)


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("R,V", [(1, 4096), (5, 33333), (64, 8192)])
def test_dense_permutation_and_random(R, V, dt):
    x = torch.randn(R, V, device="cuda", dtype=dt)
    perm = torch.stack([torch.randperm(V, device="cuda") for _ in range(R)])
    check(x, perm)                                                          # dense: idx.shape == x.shape, inverse-sort style
    check(x, torch.randint(0, V, (R, V), device="cuda"))                    # dense with duplicates


@pytest.mark.parametrize("idt", [torch.int32, torch.int64])
def test_index_dtypes(idt):
    x = torch.randn(9, 5000, device="cuda", dtype=torch.bfloat16)
    check(x, torch.randint(0, 5000, (9, 37), device="cuda").to(idt))


def test_boundaries_repeats_and_ordering():
    R, V = 6, 7001
    x = torch.randn(R, V, device="cuda", dtype=torch.float32)
    idx = torch.tensor([[0, V - 1, 0, V - 1, 5, 5, 5]] * R, device="cuda")
    check(x, idx)
    check(x, torch.arange(V - 1, V - 301, -1, device="cuda").expand(R, -1).contiguous())      # descending
    check(x, torch.full((R, 100), 3000, device="cuda"))                                        # all the same column
    idx2 = torch.randint(0, V, (R, 64), device="cuda")
    check(x, idx2.sort(dim=-1, descending=True).values)                                        # top-k style ordering


def test_noncontiguous_input_and_empty():
    base = torch.randn(10, 2 * 3000, device="cuda")
    x = base[:, ::2]                                                                           # non-contiguous
    idx = torch.randint(0, 3000, (10, 16), device="cuda")
    assert torch.equal(gather_triton(x, idx), oracle(x, idx))
    y = gather_triton(torch.randn(4, 100, device="cuda"), torch.empty(4, 0, dtype=torch.int64, device="cuda"))
    assert y.shape == (4, 0)


def test_negative_is_torch_error():
    # documents torch semantics on CPU (on the GPU an out-of-range index trips a device-side assert that aborts the process)
    x = torch.randn(3, 10)
    with pytest.raises((IndexError, RuntimeError)):
        gather_torch(x, torch.tensor([[-1], [0], [1]]))
