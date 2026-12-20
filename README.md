# Scene CV – Steps and Traffic Lights

[![ONNX smoke](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/actions/workflows/smoke.yml/badge.svg)](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/actions/workflows/smoke.yml)
[English](docs/english.md) · [核心创新点](#核心创新点) · [下载 v5.1 ONNX](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/releases/download/v5.1.0/stepsignal-v5.1.onnx) · [方法与公式](docs/method.md) · [复现指南](docs/reproduce.md) · [结果与局限](docs/results.md)

**单目街景中的行人灯色识别与地形方向判断** · 720p RGB 输入 · 单文件 ONNX · 5.41 MiB

Scene CV 研究一个尺度与方向同时变化的问题。识别远处的行人灯，需要保留只有几像素的颜色细节。判断脚前的路缘是向上还是向下，需要知道边缘两侧分别是什么地面，以及哪一侧更靠近行人。我们将这两种判断建立在同一套视觉特征上，分别输出 `signal` 和 `terrain`，两项均可独立拒判。

> [!WARNING]
> 仅用于研究与演示。模型无法判断灯头对应哪条人行道，也不测量真实高差。绿灯和平地输出均不能作为通行指令。

## 核心创新点

### 1. 用有序的地面语义过渡学习路缘方向

“路缘”标签只给出边界的位置。我们把方向定义为**沿行进方向跨过边界时，地面语义发生的有序变化**。先在已有语义掩码中拟合横向路缘线，再检查线两侧的类别纯度。近处是道路、远处是人行道时标为上路缘，交换两侧则标为下路缘。

这一定义同时进入了监督和网络结构。从已有掩码得到 **73 张上路缘、75 张下路缘**的方向弱标签，其中 47 张和 54 张进入训练集。推理时只输入 RGB，地形头联合使用近带、远带和有符号差分 `远带 − 近带`。交换近远关系会使差分变号，把两个区域合并求均值则无法表达这一变化。[标签构造](research/weak_labels.py#L32) · [方向特征](research/train.py#L302)

### 2. 让楼梯修正分支专门学习最容易引发反向误判的峰值

上下楼热图包含 12,800 个位置，最终判向却取决于少数峰值。早期逐像素训练曾使修正分支普遍压低响应。我们分别监督**正确方向的目标区域、相反方向的全图最高峰和最强的 16 个背景响应**。这使“找到台阶”和“压制反方向证据”分别受到约束。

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

修正后有 4 张下楼图从拒判变为正确，同时新增了 3 次上楼报下楼。这是同一模型内部的配对观察，无法单独归因于某一项损失。可运行 `python tools/audit.py` 逐行核算。[查看样本变化](docs/results.md#stairs) · [六轮设计演进](docs/evolution.md) · [公式、已有方法与消融方案](docs/method.md)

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

## 第一次使用，选一条路径

| 目的 | 还需要什么 | 能核对什么 |
|---|---|---|
| [离线核算](docs/reproduce.md#offline) | 仅 Python 标准库，不用 GPU 或图片 | 样本划分、28 轮选模、已存分数、混淆矩阵 |
| [运行冻结权重](#quickstart) | Python 3.12 和推理依赖 | 黑白图预期值，也可输入自己的照片 |
| [原图回放](docs/reproduce.md#replay) | 两份第三方 ZIP、SANPO 原图、CPU 推理依赖 | 逐图重新推理并对照历史汇总 |
| [两阶段重训](docs/reproduce.md#train) | 完整数据、ImageNet 初始化、Linux CUDA | 按公开配方生成新候选，未验证能重得相同权重 |

仓库直接包含 [v5.1 权重](models/stepsignal-v5.1.onnx)、训练代码和索引。**只用仓库即可核算已存记录。重新测量图像表现仍须从原发布方获取图片。** 无需访问作者的私有文件。

<a id="quickstart"></a>
## 从零开始

项目原名为 StepSignal。为兼容已有调用，Python 模块 `stepsignal`、类名 `StepSignal` 和权重文件名 `stepsignal-v5.1.onnx` 保持不变。

下载[当前源码 ZIP](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/archive/refs/heads/main.zip) 解压后，进入含有 `stepsignal.py` 的目录。使用 Git 的读者可执行以下两行。

```bash
git clone https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights.git
cd Scene-CV-Steps-and-Traffic-Lights
```

先运行 `python3.12 tools/audit.py` 核算记录，Windows 使用 `py -3.12 tools/audit.py`。预期看到选中第 28 轮，测试集最终图正确 77/131、已作答正确 77/95。接着使用 Python 3.12 创建独立环境，以下命令不依赖激活脚本。

**Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python stepsignal.py --smoke
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe stepsignal.py --smoke
```

两张合成图的预期输出如下，最后一行另打印模型摘要和运行库版本。[查看双系统检查记录](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/actions/runs/50603167429)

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

验证原图中有 1 张标红、6 张标空的图被报绿。测试集相应计数为零，仍不足以证明真实街景中没有误绿。[完整混淆矩阵和评估口径](docs/results.md)

## 授权

本项目原创代码按 [MIT](LICENSE) 发布。模型与自制索引、结果的可授权部分使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原始照片和第三方权重未随仓库分发。数据、算法来源及署名方式见 [THIRD_PARTY.md](THIRD_PARTY.md)。
