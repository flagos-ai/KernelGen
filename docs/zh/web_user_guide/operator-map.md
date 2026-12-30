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

算子广场可直接从 [FlagOS 官网](https://flagos.io/) 访问，无需账号或登录。

在顶部导航栏按以下路径进入：

**工具&平台** → **平台服务** → **算子广场**

页面打开后即可使用完整的算子浏览功能。旧版本文档中描述的 KernelGen 账号登录流程已不再是访问算子广场的前提条件。

---

算子广场用于浏览 KernelGen 各硬件平台上的算子支持情况，页面分为两个视图：

- **算子库总览**：按算子库（Torch、vLLM、SGLang 等）分类浏览，点击库卡片进入该库的算子列表，可按芯片筛选查看各厂商的加速比数据。
- **全部算子**：汇总 Flag 系列算子库（FlagGems、FlagTensor 等）所有算子的可搜索表格，支持按算子库、芯片、分类、标签、加速比阈值组合筛选。

## 算子库总览

![算子广场概览](../assets/images/operator-map-overview-zh.png)

页面顶部的芯片筛选按钮行支持以下硬件平台：

- 海光（Hygon）
- 摩尔线程（Moore Threads）
- 沐曦（MetaX）
- 天数智芯（Iluvatar）
- 寒武纪（Cambricon）
- 昆仑芯（Kunlunxin）
- 平头哥（T-Head）
- 燧原（Enflame）
- 华为（Huawei）
- 英伟达（NVIDIA）
- AMD

选择芯片后，库卡片和汇总统计（总算子数、达标库数量、厂商数、综合平均加速比）将同步更新。

点击库卡片进入该库的算子列表：

![库内算子列表](../assets/images/operator-map-list-detail-zh.png)

列表展示各算子在所选芯片上的加速比与达标状态，支持按名称搜索和组合筛选。

## 全部算子

![全部算子视图](../assets/images/operator-map-allops-zh.png)

顶部导航切换到**全部算子**后，可在一张表格中搜索和筛选所有算子。在**算子库**下拉框中选择目标库（如 FlagGems）后，表格即加载对应算子数据。
