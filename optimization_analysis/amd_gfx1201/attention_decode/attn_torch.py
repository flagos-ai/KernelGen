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

import torch
import torch.nn.functional as F


def attn_torch(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Single-token decode attention. q [B, Hq, D]; k, v [B, Hkv, S, D] (GQA: Hq % Hkv == 0); returns [B, Hq, D]."""
    out = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, scale=1.0 / math.sqrt(q.shape[-1]), enable_gqa=True)
    return out.squeeze(2)
