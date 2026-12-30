<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# Operator Playground

## Accessing Operator Playground

Open the [FlagOS homepage](https://flagos.io/) and navigate via the top menu:

**Tools & Platform** → **Platform Services** → **Operator Playground**

No account or login is required.

## Landing Page

The landing page shows a 3D chip performance visualization with per-vendor speedup statistics, a summary stats bar, and a **View Operator Library →** button.

![Operator Playground landing page](../assets/images/operator-map-overview-en.png)

The chip vendor cards show average speedup and operator counts across all qualified operators. The stats bar summarizes the platform-wide numbers:

| Metric | Value |
|--------|-------|
| Open-source operators | 2,600+ |
| Chip vendors | 20+ |
| Public operator implementation reuse | >75% |
| Operators that outperform native SDK | >80% |
| Operator test cases | >150,000 |
| Weekly operator library downloads | >80,000 |

Click **View Operator Library →** to open the library browser.

## Library Browser

The library browser shows all 15 operator libraries as cards. A category filter bar at the top lets you narrow the view:

| Tab | Libraries |
|-----|-----------|
| 全部 (15) | All libraries |
| 基础算子 (6) | FlagGems, FlagSparse, FlagBLAS, FlagTensor, FlagFFT, FlagRand |
| 训练与推理 (5) | FlagDNN, FlagAttention, FlagTrain, FlagQuant, FlagMoE |
| 引擎适配 (2) | FlagGems-vllm, FlagGems-sglang |
| 领域专用 (2) | FlagAudio, FlagCV |

![Library browser — all libraries](../assets/images/operator-map-list-en.png)

Each card shows the library name, the reference implementation it benchmarks against, and five metrics: operator count, average speedup, median speedup, operators above 1.00×, and total downloads. The **View Repository ↗** link in the top-right corner opens the library's source repository.

Click a category tab to filter the grid:

![Library browser — Training & Inference filter](../assets/images/operator-map-filter-en.png)

## Library Detail

Click a library card to open its detail page.

![FlagGems library detail](../assets/images/operator-map-list-detail-en.png)

The detail page shows:

- **Library header** — name, category badge, description, and six summary metrics: operator count, average speedup, median speedup, operators above 1.00×, downloads, and chip coverage (e.g. 11 / 11 for FlagGems).
- **Chip grid** — one card per supported chip with its average speedup and operator count. Cards are sortable by speedup (high→low or low→high) or by operator count. Click a chip card to open the per-chip operator table for that library.
- **Preview panel** (right sidebar) — shows representative operator benchmarks for the highlighted chip.
