# Scene CV – Steps and Traffic Lights

[![ONNX smoke](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/actions/workflows/smoke.yml/badge.svg)](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/actions/workflows/smoke.yml)
[论文 PDF](docs/scene-cv.pdf) · [English](#english) · [核心创新点](#核心创新点) · [仓库文件树](#tree) · [下载 v5.1 ONNX](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/releases/download/v5.1.0/stepsignal-v5.1.onnx) · [复现指南](#reproduce) · [结果速览](#结果速览)

**单目街景中的行人灯色识别与地形方向判断** · 720p RGB 输入 · 单文件 ONNX · 5.41 MiB

Scene CV 研究一个尺度与方向同时变化的问题。识别远处的行人灯，需要保留只有几像素的颜色细节。判断脚前的路缘是向上还是向下，需要知道边缘两侧分别是什么地面，以及哪一侧更靠近行人。我们将这两种判断建立在同一套视觉特征上，分别输出 `signal` 和 `terrain`，两项均可独立拒判。

> [!WARNING]
> 仅用于研究与演示。模型无法判断灯头对应哪条人行道，也不测量真实高差。绿灯和平地输出均不能作为通行指令。

**研究论文**　[《Scene CV：单目街景中的行人灯色与步行地形方向识别》](docs/scene-cv.pdf) · [下载 PDF](https://raw.githubusercontent.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/main/docs/scene-cv.pdf)

<a id="english"></a>
<details>
<summary>English overview and quick start</summary>

Scene CV reads pedestrian signal colors and terrain direction from one RGB image. A shared detector processes the full frame and three color-guided crops. Only the full frame contributes to terrain decisions. The model cannot associate a signal with a crossing or establish that a path is safe.

Run from the repository root in a Python 3.12 virtual environment.

```bash
python tools/audit.py
python -m pip install -r requirements.txt
python stepsignal.py --smoke
python stepsignal.py street.jpg
```

Supply your own photo for the last command. The CLI converts and pads the image. Direct ONNX input is RGB uint8 `[1,720,1280,3]`. Each output is an int64 array of length one.

| Code | Signal | Terrain |
|---|---|---|
| 0 | No clear response | Unknown |
| 1 | Red | Flat |
| 2 | Green | Stairs up |
| 3 | Conflict or uncertainty | Stairs down |
| 4 | — | Curb up |
| 5 | — | Curb down |

The [archived evaluation](results/benchmark.json) records 77 correct terrain decisions, 18 errors and 36 abstentions in 131 images. Light labels are crop-derived proxies. Seven validation frames labeled red or empty yielded green. [Reproduction instructions](#reproduce) cover data retrieval, replay and retraining. Retraining may yield different parameters.

</details>

## 核心创新点

### 1. 用有序的地面语义过渡学习路缘方向

“路缘”标签只给出边界的位置。我们把方向定义为**沿行进方向跨过边界时，地面语义发生的有序变化**。先在已有语义掩码中拟合横向路缘线，再检查线两侧的类别纯度。近处是道路、远处是人行道时标为上路缘，交换两侧则标为下路缘。

这一定义同时进入了监督和网络结构。从已有掩码得到 **73 张上路缘、75 张下路缘**的方向弱标签，其中 47 张和 54 张进入训练集。推理时只输入 RGB，地形头联合使用近带、远带和有符号差分 `远带 − 近带`。交换近远关系会使差分变号，把两个区域合并求均值则无法表达这一变化。[标签构造](research/weak_labels.py#L32) · [方向特征](research/train.py#L302)

### 2. 让楼梯修正分支专门学习最容易引发反向误判的峰值

上下楼热图包含 12,800 个位置，最终判向却取决于少数峰值。我们分别监督**正确方向的目标区域、相反方向的全图最高峰和最强的 16 个背景响应**。这使“找到台阶”和“压制反方向证据”分别受到约束。

修正头仅有 **1,850 个参数**。它在原始楼梯 logits 上叠加有界残差 `0.85 × tanh(Δ)`，地形分类损失在修正热图处停止反向传播。推理时，局部峰值决定楼梯类别能否进入竞争，整图上下文参与判向。灯色仍读取冻结检测器的原始通道。[修正头与梯度路径](research/train.py#L350) · [峰值监督](research/train.py#L441)

### 3. 在同一计算图内按任务分配视野与决策权

灯色分支在三条竖带中各选一处颜色峰值，将三个原生分辨率窗口和整图组成一个批次。**先在各视图内比较红绿证据，再跨视图处理冲突**，使模糊窗口不会否决另一视图中唯一明确的颜色。地形分支只采纳整图结果，保留近远关系。平地需要自身的正证据，强楼梯或路缘响应会抑制平地输出。[图内选窗与灯色判定](research/export.py#L32) · [地形门控](research/train.py#L395)

### 同一模型中，修正前后发生了什么

下表来自最终模型在同一批 52 张测试楼梯图上的训练侧记录。前两行采用相同的 0.45 峰值阈值，第三行使用完整地形决策规则。

| 读取位置 | 上楼判对 | 下楼判对 | 方向反转 | 拒判 |
|---|---:|---:|---:|---:|
| 冻结检测器原始热图 | 26/37 | 8/15 | 2 | 16 |
| 有界残差修正后 | 25/37 | 12/15 | 5 | 10 |
| 融合整图上下文后 | 26/37 | 12/15 | 5 | 9 |

修正后有 4 张下楼图从拒判变为正确，同时新增了 3 次上楼报下楼。这是同一模型内部的配对观察，无法单独归因于某一项损失。可运行 `python tools/audit.py` 逐行核算。[逐图记录](results/stair_readouts.jsonl) · [论文第 3.2 节](docs/scene-cv.pdf)

该方法沿用 MobileNetV3、中心热图检测及借鉴 EfficientViM 的隐状态混合。StateMixer 没有实现标准 Mamba 的选择性扫描。

## 一张图如何得到两个输出

```mermaid
flowchart LR
    A["RGB · 1280 × 720"] --> B["整图等比缩放与补边"]
    A --> C["三条竖带各取一处颜色峰值"]
    C --> D["3 个 192 × 192 局部窗口"]
    B --> E["4 个视图批处理<br/>共享检测器"]
    D --> E
    E --> F["全部视图<br/>先比较红绿，再判断冲突"]
    E --> G["仅整图<br/>有界残差修正楼梯热图"]
    E --> J["仅整图<br/>近远带有序差分"]
    G --> K["空间门控与上下文融合"]
    J --> K
    F --> H["signal"]
    K --> I["terrain"]
```

一次 ONNX 调用内部处理四个视图，不能按一次单视图的开销估计性能。地形结果取批次中的整图位置。

## 结果速览

下表来自发布权重的[历史 ONNX 回放](results/benchmark.json)。测试集分别标注地形和灯色，不能据此推算两项同时正确的概率。

| 测试项 | 结果 | 如何理解 |
| --- | ---: | --- |
| 地形全样本正确率 | 77 / 131 = 58.78% | 未知计入分母 |
| 地形作答覆盖率 | 95 / 131 = 72.52% | 36 张拒判 |
| 地形已作答正确率 | 77 / 95 = 81.05% | 仍有 18 次错判 |
| 上楼 / 下楼正确数 | 26 / 37 · 12 / 15 | 共 5 次方向反转 |
| 上路缘 / 下路缘正确数 | 8 / 14 · 5 / 15 | 语义掩码生成的弱标签 |
| 原图红灯 / 绿灯召回 | 36 / 52 · 43 / 65 | 沿用局部窗口的代理标签 |

验证原图中有 1 张标红、6 张标空的图被报绿。测试集相应计数为零，仍不足以证明真实街景中没有误绿。[论文表 2、表 3](docs/scene-cv.pdf) · [回放数据](results/benchmark.json)

<a id="tree"></a>
## 仓库文件树

[![Scene CV 目录树，按功能标注每个文件的用途](assets/repository-tree.svg)](assets/repository-tree.svg)

[正式模型](models/) · [推理入口](stepsignal.py) · [算法与训练](research/) · [数据索引](data/) · [实验记录](results/) · [复核工具](tools/) · [研究论文](docs/scene-cv.pdf)

<a id="reproduce"></a>
## 复现指南

| 目的 | 还需要什么 | 能核对什么 |
|---|---|---|
| [离线核算](#offline) | Python 3.12 标准库，不用 GPU 或图片 | 样本划分、28 轮选模、已存分数、混淆矩阵 |
| [运行冻结权重](#quickstart) | Python 3.12 和推理依赖 | 黑白图预期值，也可输入自己的照片 |
| [原图回放](#replay) | 先[恢复评估数据](#data)，再用 CPU 回放 | 逐图重新推理并对照历史汇总 |
| [两阶段重训](#train) | 先[恢复完整数据](#data)，再用 Linux CUDA 训练 | 按公开配方生成新候选，未验证能重得相同权重 |

仓库直接包含 [v5.1 权重](models/stepsignal-v5.1.onnx)、训练代码和索引。**只用仓库即可核算已存记录。重新测量图像表现仍须从原发布方获取图片。** 无需访问作者的私有文件。

<a id="offline"></a>
### 1. 下载代码与核算记录

下载[当前源码 ZIP](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/archive/refs/heads/main.zip) 并解压，或用 Git 克隆。以下命令均从含 `stepsignal.py` 的仓库根目录运行。

```bash
git clone https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights.git
cd Scene-CV-Steps-and-Traffic-Lights
git rev-parse HEAD
```

如需固定实验代码、论文和目录树，可在克隆时加 `--branch v5.1.4`，或直接下载[v5.1.4 源码 ZIP](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/archive/refs/tags/v5.1.4.zip)。记录源码提交号和 [ONNX 摘要](SHA256SUMS)。该标签与 v5.1.0 的模型字节相同。

在 Linux 运行 `python3.12 tools/audit.py`，Windows 运行 `py -3.12 tools/audit.py`。

核算工具只用标准库。它会核对 README 结果表、论文与目录树的文件入口。它检查 [SHA256SUMS](SHA256SUMS)，调用与数据准备共用的[清单构建逻辑](research/cohort.py)，校验基础图像框、两个阶段的划分、原图去重、历史排序和整数混淆矩阵。另外会联合 [103 条楼梯判向记录](results/stair_readouts.jsonl) 核算修正前后发生的方向变化。保存的地形分数可用于重新计算 AUC 并核对阈值和分差。关键行应为

```text
Index OK: stage A 880/212/177, stage B 572/278/256 (train/val/test)
Selected epoch 28 eligible under maturity preference 0
test saved scores: macro AUC 0.865660, argmax 87/131, accepted 97, correct 77
test ONNX matrix: correct 77/131, when decided 77/95
```

第二行末尾的 0 表示没有轮次达到选模规则中平地正确率 55% 的偏好，详见[逐轮记录](results/history.jsonl)和[论文第 3.1 节](docs/scene-cv.pdf)。核算过程不调用模型。历史最终图只保存了汇总，新回放会保留逐图输出。

<a id="quickstart"></a>
### 2. 运行正式权重

项目更名为 Scene CV 后，保留了入口文件名 `stepsignal.py` 和权重路径 `models/stepsignal-v5.1.onnx`，以兼容已有调用接口和已发布的文件摘要。

仅核算历史数据可跳过本节。使用 Python 3.12 创建隔离环境，黑白图检查只验证模型加载、接口与两个合成输入。

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python stepsignal.py --smoke
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe stepsignal.py --smoke
```

两张合成图的预期输出如下，最后一行另打印模型摘要和运行库版本。[查看双系统检查记录](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/actions/workflows/smoke.yml)

```text
RGB 0: signal=0 terrain=0
RGB 255: signal=0 terrain=0
```

要看自己的图片，把命令末尾的 `--smoke` 替换为实际图片路径，如 `"street.jpg"`。仓库不附街景照片。命令行输出 JSON，包含 `signal`、`terrain` 和两个标签名。程序会等比缩放、补灰边、检查权重摘要。Python 调用时可复用会话。

```python
import cv2
from stepsignal import StepSignal

model = StepSignal()
bgr = cv2.imread("street.jpg")  # 改成你的图片路径
if bgr is None:
    raise ValueError("图片不存在或无法解码")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
signal, terrain = model.predict(rgb)
print(signal, terrain)
```

| ONNX 节点 | 张量 | 含义 |
| --- | --- | --- |
| `image` | uint8 [1, 720, 1280, 3] | NHWC、RGB、0–255，图外不归一化 |
| `signal` | int64 [1] | 0 无明确灯色响应 · 1 红 · 2 绿 · 3 冲突或不确定 |
| `terrain` | int64 [1] | 0 未知 · 1 平地 · 2 上楼 · 3 下楼 · 4 上路缘 · 5 下路缘 |

输出表中的形状为运行时形状。部分运行库会把 `terrain` 的静态维度显示为 `Castterrain_dim_0`，调用时仍需核对实际数组长度。

单文件，固定输入，opset 17。无额外权重文件。SHA-256 见 [SHA256SUMS](SHA256SUMS)。

<a id="data"></a>
### 3. 恢复公开数据

下文使用 Linux shell，在仓库根目录运行。重新打开终端后先执行 `source .venv/bin/activate`。回放和重训共用下载目录，选择一种准备方式即可。

先阅读原始来源条款。两份 ZIP 合计约 549 MiB，另需为 SANPO 缓存和生成的图像预留磁盘空间。保留压缩包和内部路径。下载服务可能要求登录或确认条款，这时使用 [Mendeley v2](https://data.mendeley.com/datasets/7m97gp4yz9/2) 与 [Kaggle v3](https://www.kaggle.com/datasets/yesangwoo/pedestrian-traffic-light-detection-dataset/versions/3) 的数据集页面，将两个文件按以下名称保存。

```bash
mkdir -p downloads
curl -fL --retry 3 'https://data.mendeley.com/public-api/zip/7m97gp4yz9/download/2' -o downloads/stair.zip
curl -fL --retry 3 'https://www.kaggle.com/api/v1/datasets/download/yesangwoo/pedestrian-traffic-light-detection-dataset?datasetVersionNumber=3' -o downloads/yes.zip
```

| 历史文件 | 归档 SHA-256 |
|---|---|
| stair.zip | `503f7828c7d8bdb077f24181f9d13dabba430e9664eef53fe9fa0e8f5d3b06a8` |
| yes.zip | `7b834563183516c1854f2f2a13ff8aa6da0fe1fbeb858db7eadcb8644d13729c` |

网站重新封装可能改变外层摘要。[prepare.py](research/prepare.py) 对实际读取的每个原图成员进行 SHA-256 核对。第三个来源 [SANPO Real](https://google-research-datasets.github.io/sanpo_dataset/) 由脚本按清单下载相应的左目 PNG 并缓存至 `downloads/sanpo/`。无需私人网盘和 API 密钥。

**仅回放**。准备 534 条阶段 B 记录，其中 248 条带地形标签、286 条为灯图窗口。仅拉取 145 张 SANPO 原图，不生成阶段 A 训练清单。

```bash
python research/prepare.py --archives downloads --out workspace-eval --evaluation-only
```

**完整重训**。准备 1,269 条阶段 A 记录和 1,106 条阶段 B 记录。该目录也可用于回放。两条路径使用不同输出目录，已下载的原图可以复用。

```bash
python research/prepare.py --archives downloads --out workspace --verify-masks
```

完整模式会建立阶段 A 的 `manifest.jsonl` 和阶段 B 的 `manifest_fused.jsonl`。可选的 `--verify-masks` 重新读取分割图、使用 R 通道语义 ID 复算代理标签。省略它仍会校验 RGB 原图摘要。脚本会检查生成清单和文件是否齐全，最后打印 `Stage B records 534` 或 `Stage B records 1106` 以及工作目录。若网络失败，可换新输出目录重试。若某张图内容不匹配，先核对来源版本和缓存，不应绕过摘要。数据源持续可用性由原发布方决定。

<details>
<summary>数据索引、样本划分与弱标签规则</summary>


- [sources.jsonl](data/sources.jsonl) 按阶段 A 的顺序列出 1,269 条记录。每行含公开压缩包成员路径、原图摘要、分组、划分、`[x,y,w,h]` 裁剪框和裁剪内的 `[class,x1,y1,x2,y2]` 目标。检测类别 0–3 分别为上楼、下楼、红灯、绿灯。空框列表为负窗口。楼梯 XML 框已转换，灯图提供固定裁剪位置和筛选后的框。
- [selection.jsonl](data/selection.jsonl) 按阶段 B 的顺序列出 1,106 条记录。行号和 `source_row` 均从 0 开始。后者引用阶段 A 的记录。其余行用 SANPO 会话、相机、帧号定位原图，含地形标签。楼梯按首框方向映射到地形 2 或 3。灯图只做回归检查，不参与阶段 B 梯度更新。
- 阶段 A 和灯图裁剪使用 JPEG 质量 97。SANPO 和信号灯原图缓存为质量 95。公开索引省去历史绝对路径和私有缓存名。相同原图哈希与同一分组不得跨划分。此检查不能排除不同哈希的近重复或采集域偏差。

| 阶段 | 划分 | 楼梯 | 信号灯窗口 | SANPO | 合计 |
|---|---|---:|---:|---:|---:|
| A | 训练 | 271 | 609 | 0 | 880 |
| A | 验证 | 51 | 161 | 0 | 212 |
| A | 测试 | 52 | 125 | 0 | 177 |
| B | 训练 | 271 | 0 | 301 | 572 |
| B | 验证 | 51 | 161 | 66 | 278 |
| B | 测试 | 52 | 125 | 79 | 256 |

阶段 B 共使用 446 张 SANPO 帧，胸前 372 张、头戴 74 张。[弱标签规则](research/weak_labels.py)检查近处与远处的道路、人行道比例和路缘线方向。近为道路、远为人行道时推定上路缘，反向推定下路缘。平地要求中央地面区域中可行走类别占比至少 75%，并限制障碍物等类别。真实高度、坡道和无障碍切口均可能使这些假设失效。

</details>

<a id="replay"></a>
### 4. 回放发布权重

以下使用轻量目录。若已按完整路径准备，将 `workspace-eval` 换成 `workspace`。建议先回放正式权重，再开始重训，避免把数据差异和训练差异混在一起。

```bash
python research/benchmark.py --data workspace-eval --output replay.json
python tools/compare.py replay.json
```

回放前会按行比对冻结清单，检查图片是否存在。完成后打开 `replay.json`。其中 `runtime` 记录依赖版本，`observations.val` 和 `observations.test` 下的 `terrain`、`signal_crop_720p`、`signal_full_720p` 分别给出每张图的预测和可用标签，`observations.stress` 保存 36 条压力输入的输出。图像路径相对于数据工作目录。

`tools/compare.py` 对比权重摘要、长度、接口状态、两组汇总表和压力图计数。退出码 0 表示上述字段全部相符。出现差异时会列出 JSON 字段路径和期望值、实际值。历史存档没有完整的逐图输出，相同汇总无法证明每张图都相同。该命令仅针对正式权重，候选模型请独立报告结果。

对照[归档结果](results/benchmark.json)时，优先比较两组地形混淆矩阵、灯色计数及压力图输出。验证灯图 161 个窗口对应 160 张去重原图，测试 125 个窗口对应 125 张原图。回放脚本另测 10 次黑图 CPU 耗时，时间不作为数值复现条件。默认使用 CPU 依赖。记录运行时版本、执行提供程序、环境与任何差异。建议在新环境执行 `python -m pip freeze > runs-environment.txt` 留存依赖。

<a id="train"></a>
### 5. 重新训练并导出候选模型

需 Linux、CUDA GPU 和完整模式的数据。以下按 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/#v280) 选用 CUDA 12.8 轮子，需核对驱动兼容性。它与历史训练环境有差异。归档阶段 B 为 NVIDIA L4，PyTorch 版本字符串见 [recipe.json](results/recipe.json)。公开配方尚未通过完整重训验证。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r research/requirements.txt
python -m pip check
python -m pip freeze > runs-environment.txt
python research/pretrain.py --data workspace --run runs/base --recipe joint22 --epochs 55 --batch 16 --size 320 --workers 2 --seed 42 --fp32
python research/train.py --data workspace --base runs/base/best.pt --out runs/fused
python research/benchmark.py --data workspace --model runs/fused/candidate.onnx --output replay-candidate.json
```

1. **基础检测器**。脚本自动获取 MobileNetV3-Small 的 ImageNet 初始化。使用四类中心点监督和 DIoU 辅助项，AdamW 主干学习率 0.0002，其余 0.001，余弦退火。按验证 mAP50–95 保存 `best.pt`。阶段 A 训练计划为 55 轮，重训应按当次验证结果选模。公开存档中没有原始阶段 A 逐轮日志，无法独立核验其历史最优轮次。恢复阶段 A 时使用原参数追加 `--resume`。
2. **地形适配**。冻结检测器，不加载历史修正头。种子 42，FP32，批量 24，共 28 轮。修正头和上下文头学习率分别为 0.0012、0.0016，AdamW 权重衰减 0.015，余弦退火。五类有标签样本依次为 200、173、98、47、54。各类按频次倒数有放回采样。另生成 round(572 × 0.58) 个背景槽位，实际背景抽样权重占比为 1.15 / 6.15，约 18.7%。
3. **验证和导出**。阶段 B 先锁定选模结果和阈值，再评估测试集。输出 `best_heads.pt`、`history_fused.jsonl`、`policy_fused.json`、`RESULT_FUSED.json`、`export_fused.json` 和 `candidate.onnx`。导出时检查标准算子、单文件、输出类型及少量样本的整数一致性。新输出保存在 `runs/`，不覆盖正式文件。

<details>
<summary>常见中断与处理</summary>


| 现象 | 处理方式 |
|---|---|
| ZIP 无法打开，或下载到 HTML | 从原站手动下载相同版本，保留内部路径。Kaggle 也可将 `www.kaggle.com/api/v1` 换为 `api.kaggle.com/v1`，保留版本参数。 |
| 网络中断后输出目录已存在 | 保留 `downloads/`，换一个新的 `--out`，后续命令同步改 `--data`。只有完成数据准备后才会写清单。 |
| 原图 SHA-256 不符 | 核对文件路径、版本和下载是否完整。不要直接修改索引中的摘要。 |
| 找不到 `manifest.jsonl` | 轻量回放目录仅有 `manifest_fused.jsonl`。训练需要完整路径。 |
| `FileExistsError` 指向结果路径 | 回放与阶段 B 均要求新目标。更换 `--output` 文件名或 `--out` 目录。 |
| 汇总对比出现差异 | 保存两份报告，先检查权重身份、图像版本、OpenCV 和 ONNX Runtime 版本、执行提供程序，再定位具体类别与计数。 |

</details>

**复现边界**　可直接核对冻结权重、样本映射、历史选模与指标。原始中间权重和第三方图片未发布，重训从公开的 ImageNet 初始化开始。阶段 A 由保留的基础实现与加权损失整理，阶段 B 保留融合和导出计算逻辑。历史清单和基础检查点摘要只用于来源追踪，重新生成的清单改过路径和字段，文件摘要会不同。固定种子也无法消除 CUDA、编解码器、库版本和浮点运算顺序差异。精确复现推理请使用发布权重，报告重训时单独列明新模型的摘要和指标。

## 授权

本项目原创代码按 [MIT](LICENSE) 发布。模型与自制索引、结果的可授权部分使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原始照片和第三方权重未随仓库分发。数据、算法来源及署名方式见 [THIRD_PARTY.md](THIRD_PARTY.md)。
