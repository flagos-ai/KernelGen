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

算子广场用于浏览 KernelGen 各硬件平台上的算子支持情况。页面顶部提供两个视图标签：

- **算子库总览**（Operator Library Overview）：按算子库（Torch、vLLM、SGLang 等）分类浏览，点击库卡片进入该库的算子列表，可按芯片筛选查看各厂商的加速比数据。
- **全部算子**（All Operators）：汇总 Flag 系列算子库（FlagGems、FlagTensor、FlagAudio、FlagSparse、FlagDNN、FlagBLAS、FlagFFT）所有算子的可搜索表格，支持按算子库、芯片、标签、分类、加速比阈值组合筛选。

页面顶部全局统计显示：**1,899** 个算子在 5 个及以上芯片上达标（≥ 0.8×），覆盖 **11** 家厂商。

## 算子库总览

![算子广场概览](../assets/images/operator-map-overview-zh.png)

页面顶部的芯片筛选按钮行支持以下硬件平台：

- All chips（全部芯片）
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

选择芯片后，库卡片和汇总统计（总算子数、综合平均加速比）将同步更新。当前可用的算子库如下：

| 算子库 | 算子数 | 综合平均加速比（全部芯片） |
|--------|--------|--------------------------|
| Torch | 1,772 | 2.01× |
| vLLM | 133 | 1.88× |
| SGLang | 206 | 9.89× |
| TensorFlow | 35 | 1.62× |
| Megatron | 34 | 3.58× |
| OpenCV | — | 即将上线 |
| DeepSpeed | — | 即将上线 |
| TE | — | 即将上线 |

点击库卡片进入该库的算子列表：

![库内算子列表](../assets/images/operator-map-list-detail-zh.png)

库详情视图顶部显示库名、当前激活的库与芯片筛选标签，以及三项汇总数字：算子数、平均加速比、达标厂商数。表格列依次为**算子名**、**算子库**、**分类**、**标签**、各芯片加速比列，以及**实现**（View code ↗）。

## 全部算子

![全部算子视图](../assets/images/operator-map-allops-zh.png)

点击顶部标签切换至**全部算子**，可在一张表格中搜索和筛选所有算子。筛选行提供以下控件：

- **Operator Library** 下拉框——选择目标算子库（FlagGems、FlagTensor、FlagAudio、FlagSparse、FlagDNN、FlagBLAS、FlagFFT）或保持"All libraries"
- **Chip** 下拉框——按硬件厂商筛选
- **Label** 字段——按标签筛选
- **Category** 字段——按算子分类筛选
- **Search operator name…** 搜索框——实时按名称过滤

![算子库下拉选项](../assets/images/operator-map-allops-dropdown-zh.png)

以上筛选条件可任意组合使用。结果数量以"Filtered N / 2,488 operators in total"实时更新。

![按名称搜索算子](../assets/images/operator-map-search-zh.png)

结果表格每行展示算子名称、所属算子库、分类、标签、各芯片加速比（≥ 1.0× 显示绿色，低于阈值显示 ⚠ 警告），以及跳转至实现代码的 **View code ↗** 链接。
