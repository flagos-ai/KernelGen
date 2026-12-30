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

The Operator Playground lets you browse operator support across the hardware platforms supported by KernelGen. The page has two views:

- **Libraries**: browse operators grouped by library (Torch, vLLM, SGLang, etc.). Click a library card to open its operator list, and use the chip filter to view per-vendor speedup data.
- **All Operators**: a searchable table of all operators from the Flag-series libraries (FlagGems, FlagTensor, etc.), with combined filters for library, chip, category, label, and minimum speedup.

## Libraries

![Operator Playground overview](../assets/images/operator-map-overview-en.png)

The chip filter row at the top of the page supports the following hardware platforms:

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

Selecting a chip updates the library cards and summary statistics (total operators, qualified libraries, vendors, and average speedup) accordingly.

Click a library card to open its operator list:

![Operator list within a library](../assets/images/operator-map-list-detail-en.png)

The list shows each operator's speedup and qualification status on the selected chips, with search by name and combined filters.

## All Operators

![All Operators view](../assets/images/operator-map-allops-en.png)

Switch to **All Operators** in the top navigation bar to search and filter every operator in one table. Select a library from the **Library** dropdown (such as FlagGems) to load the corresponding operator data.
