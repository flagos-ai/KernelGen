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

"""Extended correctness tests (Step 1.2c item 6). Oracle: bit-exact row copy computed independently (CPU advanced indexing for tables <= ~300 MB, GPU advanced indexing `table[idx]`
for the big table), never the candidate. Contract: index values must lie in [0, V); torch.index_select raises on negative/out-of-range indices, the kernel's behaviour there is undefined and not tested
(test_negative_is_torch_error only documents torch's behaviour). Duplicate / unsorted indices are valid."""
import pytest
import torch

from index_select_torch import index_select_torch
from index_select_triton import index_select_triton

DT = [torch.bfloat16, torch.float32]


def oracle(table, idx):
    if table.numel() * table.element_size() <= 300 * 2**20:
        return table.cpu()[idx.cpu().long()].cuda()
    return table[idx.long()]


def check(table, idx):
    y = index_select_triton(table, 0, idx)
    assert y.shape == (idx.numel(), table.shape[1]) and y.dtype == table.dtype and y.device == table.device and y.is_contiguous()
    assert torch.equal(y, oracle(table, idx))
    return y


@pytest.mark.parametrize("dt", DT)
@pytest.mark.parametrize("V,D", [(1000, 1000), (32000, 2048), (4099, 2880), (8192, 3000), (20000, 5120), (3000, 4097)])
@pytest.mark.parametrize("n", [1, 7, 33, 256, 1000])
def test_random(V, D, n, dt):
    table = torch.randn(V, D, device="cuda", dtype=dt)
    idx = torch.randint(0, V, (n,), device="cuda")
    check(table, idx)


@pytest.mark.parametrize("idt", [torch.int32, torch.int64])
def test_index_dtypes(idt):
    table = torch.randn(5000, 2048, device="cuda", dtype=torch.bfloat16)
    idx = torch.randint(0, 5000, (97,), device="cuda").to(idt)
    check(table, idx)


def test_repeated_reversed_and_boundaries():
    V, D = 7000, 2880
    table = torch.randn(V, D, device="cuda", dtype=torch.bfloat16)
    check(table, torch.full((50,), 1234, device="cuda"))                                   # all the same row
    check(table, torch.arange(V - 1, -1, -1, device="cuda")[:3000])                         # reversed, out of order
    check(table, torch.tensor([0, V - 1, 0, V - 1, 5, 5, 5], device="cuda"))               # first/last row, duplicates
    check(table, torch.randperm(V, device="cuda"))                                         # a permutation of all rows
    check(table, torch.randint(0, 8, (4000,), device="cuda"))                              # heavy duplicates


def test_large_table_prefill_like():
    V, D = 151936, 4096                                                                    # 1.2 GB bf16 embedding
    table = torch.randn(V, D, device="cuda", dtype=torch.bfloat16)
    check(table, torch.randint(0, V, (2048,), device="cuda"))
    check(table, torch.tensor([0, V - 1, V // 2], device="cuda"))
    del table


def test_noncontiguous_table_and_empty_index():
    base = torch.randn(3000, 2 * 2048, device="cuda", dtype=torch.float32)
    t = base[:, :2048]                                                                     # row-strided view (stride 4096)
    idx = torch.randint(0, 3000, (40,), device="cuda")
    y = index_select_triton(t, 0, idx)
    assert torch.equal(y, base.cpu()[idx.cpu().long(), :2048].cuda())
    table = torch.randn(100, 64, device="cuda")
    y = index_select_triton(table, 0, torch.empty(0, dtype=torch.int64, device="cuda"))
    assert y.shape == (0, 64)


def test_negative_is_torch_error():
    # documents torch semantics on CPU (on the GPU a negative index trips a device-side assert that aborts the process): negative / out-of-range indices are errors, not wrap-around
    table = torch.randn(10, 8)
    with pytest.raises((IndexError, RuntimeError)):
        index_select_torch(table, 0, torch.tensor([-1]))
