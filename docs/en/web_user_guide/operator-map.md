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

# Operator Map

The Operator Map lets you browse the support status of operators across all hardware platforms supported by KernelGen. Use it to quickly check which operators are available on a given chip, or to find which chips support a specific operator.

## Overview

![Operator Map overview](../assets/images/operator-map-overview-en.png)

The Operator Map page is divided into two main areas:

- **Filter panel** (left): select one or more hardware platforms to narrow the view.
- **Operator list** (right): displays operators with their support status for each selected platform.

## Filter by Hardware Platform

![Hardware filter panel](../assets/images/operator-map-filter-en.png)

Click any chip name in the filter panel to show only the operators for that platform. You can select multiple chips at once to compare support across platforms. The list of supported platforms includes: NVIDIA, Huawei Ascend, Hygon, Iluvatar, MetaX, Moore Threads, Sunrise, Tsingmicro, Kunlun, Enflame, and AMD.

## Operator List and Status

![Operator list with status tags](../assets/images/operator-map-list-en.png)

Each row in the operator list shows:

- **Operator name**: the name of the operator as used in the FlagGems library.
- **Status tags**: one tag per selected hardware platform, indicating the support level.

| Status | Meaning |
|--------|---------|
| Supported | The operator is fully supported on this platform. |
| In Progress | Support is under active development. |
| Not Supported | The operator is not currently supported on this platform. |

## Search

Use the search box at the top of the operator list to filter by operator name. The list updates as you type.
