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

## 进入算子广场

算子广场可直接访问：<https://flagos-operator-plaza.space.mcode.cn/>，无需账号或登录。

也可从 [FlagOS 官网](https://flagos.io/) 顶部导航进入：

**工具** → **算子广场**

## 首页

首页展示一个 3D 芯片性能可视化图，包含各厂商的加速比统计、全局汇总数据栏，以及**查看算子库 →** 按钮。

![算子广场首页](../assets/images/operator-map-overview-zh.png)

芯片厂商卡片显示各厂商在全部达标算子上的平均加速比与算子数量。数据栏汇总了平台整体数据：

| 指标 | 数值 |
|------|------|
| 开源算子数量 | 2,600+ |
| 芯片厂商 | 20+ |
| 公共算子实现复用率 | >75% |
| 算子性能超过原生 SDK | >80% |
| 算子测例 | >15 万 |
| 算子库每周下载量 | >8 万次 |

点击**查看算子库 →** 进入算子库浏览页。

## 算子库浏览

算子库浏览页以卡片形式展示全部 15 个算子库。顶部的分类筛选栏可按类别缩小范围：

| 标签 | 包含算子库 |
|------|-----------|
| 全部（15） | 全部算子库 |
| 基础算子（6） | FlagGems、FlagSparse、FlagBLAS、FlagTensor、FlagFFT、FlagRand |
| 训练与推理（5） | FlagDNN、FlagAttention、FlagTrain、FlagQuant、FlagMoE |
| 引擎适配（2） | FlagGems-vllm、FlagGems-sglang |
| 领域专用（2） | FlagAudio、FlagCV |

![算子库浏览页——全部算子库](../assets/images/operator-map-list-zh.png)

每张卡片显示算子库名称、所对标的参考实现（对标），以及五项指标：算子数、平均加速比、中位加速比、超过 1.00× 算子数，以及总下载量。右上角的**进入仓库 ↗** 链接可跳转至该库的源码仓库。

点击分类标签可筛选卡片网格：

![算子库浏览页——训练与推理筛选](../assets/images/operator-map-filter-zh.png)

## 算子库详情

点击任意算子库卡片，进入该库的详情页。

![FlagGems 算子库详情](../assets/images/operator-map-list-detail-zh.png)

详情页包含以下内容：

- **库信息头部** — 库名、分类标签、描述，以及六项汇总指标：算子数、平均加速比、中位加速比、超过 1.00× 的算子数、下载量，以及芯片覆盖数（如 FlagGems 为 11 / 11）。
- **芯片网格** — 每块已适配芯片对应一张卡片，显示该芯片的平均加速比与算子数。卡片支持按加速比（从高到低或从低到高）或算子数排序。点击芯片卡片可查看该库在该芯片上的算子明细表。
- **预览面板**（右侧边栏） — 展示当前选中芯片的代表性算子基准测试数据。
