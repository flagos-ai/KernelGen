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

# 算子广场

算子广场支持浏览 KernelGen 所有已适配硬件平台上的算子支持状态。您可以快速查看某款芯片支持哪些算子，或找到支持某个算子的芯片列表。

## 概览

![算子广场概览](../assets/images/operator-map-overview-zh.png)

算子广场页面分为两个主要区域：

- **筛选面板**（左侧）：选择一个或多个硬件平台以缩小显示范围。
- **算子列表**（右侧）：展示算子名称及其在各所选平台上的支持状态。

## 按硬件平台筛选

![硬件平台筛选面板](../assets/images/operator-map-filter-zh.png)

在筛选面板中点击芯片名称，即可只显示该平台的算子。可同时选择多款芯片，横向对比各平台的支持情况。目前支持的平台包括：NVIDIA、华为昇腾、海光、天数智芯、沐曦、摩尔线程、曦望、清微智能、昆仑芯、燧原和 AMD。

## 算子列表与状态

![含状态标签的算子列表](../assets/images/operator-map-list-zh.png)

算子列表中的每一行显示：

- **算子名称**：FlagGems 库中使用的算子名。
- **状态标签**：每个已选硬件平台对应一个标签，表示支持程度。

| 状态 | 含义 |
|------|------|
| Supported | 该算子在此平台上已完全支持。 |
| In Progress | 该算子的支持正在积极开发中。 |
| Not Supported | 该算子目前不支持此平台。 |

## 搜索

使用算子列表顶部的搜索框按算子名称筛选。输入时列表实时更新。
