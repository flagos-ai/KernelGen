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

from rms_norm_torch import rms_norm_torch
from rms_norm_triton import rms_norm_triton


@pytest.mark.parametrize("M", [1, 8, 33, 64, 256])
@pytest.mark.parametrize("H", [1024, 2048, 2880, 3000, 4096, 8192])
def test_rms_norm(M, H):
    x = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(H, device="cuda", dtype=torch.bfloat16)
    y = rms_norm_triton(x, w)
    # structural checks (a plain assert_close accepts some malformed outputs)
    assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, rms_norm_torch(x, w), atol=2e-2, rtol=2e-2)


def test_rms_norm_large_values_finite():
    x = (torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16) * 1e3)
    w = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(rms_norm_triton(x, w)).all()
