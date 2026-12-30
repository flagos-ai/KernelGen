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

Operator Playground is accessible directly from the [FlagOS homepage](https://flagos.io/) — no account or login is required.

Navigate there through the top menu bar:

**Tools & Platform** → **Platform Services** → **Operator Playground** (算子广场)

The page opens immediately with the full operator browser. The KernelGen account login described in earlier versions of this guide is no longer required to access Operator Playground.

---

The Operator Playground lets you browse operator support across the hardware platforms supported by KernelGen. The page has two views, selectable from the top tab bar:

- **Operator Library Overview**: browse operators grouped by library (Torch, vLLM, SGLang, etc.). Click a library card to open its operator list, and use the chip filter to view per-vendor speedup data.
- **All Operators**: a searchable table of all operators from the Flag-series libraries (FlagGems, FlagTensor, FlagAudio, FlagSparse, FlagDNN, FlagBLAS, FlagFFT), with combined filters for library, chip, label, category, and minimum speedup.

The global summary bar shows totals across all data: **1,899** operators qualified on 5 or more chips (≥ 0.8×), and **11** vendors covered.

## Operator Library Overview

![Operator Playground overview](../assets/images/operator-map-overview-en.png)

The chip filter row supports the following hardware platforms:

- All chips
- Hygon
- Moore Threads
- MetaX
- Iluvatar
- Cambricon
- Kunlunxin
- T-Head
- Enflame
- Huawei
- NVIDIA
- AMD

Selecting a chip updates the library cards and summary statistics (total operators, overall average speedup) accordingly. The libraries currently available are:

| Library | Operators | Avg speedup (All chips) |
|---------|-----------|------------------------|
| Torch | 1,772 | 2.01× |
| vLLM | 133 | 1.88× |
| SGLang | 206 | 9.89× |
| TensorFlow | 35 | 1.62× |
| Megatron | 34 | 3.58× |
| OpenCV | — | Coming soon |
| DeepSpeed | — | Coming soon |
| TE | — | Coming soon |

Click a library card to open its operator list:

![Operator list within a library](../assets/images/operator-map-list-detail-en.png)

The library detail view shows the library name, active library and chip filter tags, and three summary numbers: operators, avg speedup, and vendors qualified. The table columns are **Operator**, **Library**, **Category**, **Label**, chip speedup columns, and **Implementation** (View code ↗).

## All Operators

![All Operators view](../assets/images/operator-map-allops-en.png)

Switch to **All Operators** in the top tab bar to search and filter every operator in one table. The filter row provides:

- **Operator Library** dropdown — select a library (FlagGems, FlagTensor, FlagAudio, FlagSparse, FlagDNN, FlagBLAS, FlagFFT) or leave at "All libraries"
- **Chip** dropdown — filter by hardware vendor
- **Label** field — filter by label tag
- **Category** field — filter by operator category
- **Search operator name…** — real-time name search

![Operator Library dropdown options](../assets/images/operator-map-allops-dropdown-en.png)

You can combine any of these filters. The result count shown as "Filtered N / 2,488 operators in total" updates live.

![Searching operators by name](../assets/images/operator-map-search-en.png)

Each row in the results table shows the operator name, its library, category, label tags, per-chip speedup values (green for ≥ 1.0×, flagged with ⚠ for below threshold), and a **View code ↗** link to the implementation.
