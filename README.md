# StepSignal

[![ONNX smoke](https://github.com/YZQForest/StepSignal/actions/workflows/smoke.yml/badge.svg)](https://github.com/YZQForest/StepSignal/actions/workflows/smoke.yml)
[English](docs/english.md) · [核心创新点](#核心创新点) · [下载 v5.1 ONNX](https://github.com/YZQForest/StepSignal/releases/download/v5.1.0/stepsignal-v5.1.onnx) · [方法与公式](docs/method.md) · [复现指南](docs/reproduce.md) · [结果与局限](docs/results.md)

**一张街景图，两个分别判定的观测值。** StepSignal 同时识别行人信号灯颜色和前方地形。交付物是一个 5,671,770 字节的 ONNX 文件，包含候选窗口选择、特征提取、融合与拒判。调用方只需准备一张 RGB 图像。

> [!WARNING]
> 本项目用于视觉研究和演示。绿灯只表示画面中的颜色证据，不能确定灯头对应哪条人行道。平地类别不能证明路径安全。**禁止据此发出过街或行走指令。**

## 核心创新点

一盏很远的行人灯需要放大来看。判断路缘是向上还是向下，又要看清边缘两侧的地面。StepSignal 把这两种需求放在同一张计算图里，**灯色结合整图与局部，地形只用整图**。

| 要解决的问题 | StepSignal 的做法 | 读代码时看哪里 |
|---|---|---|
| 整图缩小后，远处灯头可能只剩几个像素 | **分区选窗**。在原图左、中、右三个区域各找一个颜色峰值，各取一个 192 × 192 窗口。整图和三个局部窗口共用一套检测器参数。明确红绿同时出现时输出冲突。 | [四视图构造和投票](research/export.py#L32) |
| 加强楼梯方向识别时，怎样保留原来的灯色能力 | **有界热图修正**。冻结检测器，对上下楼两个通道分别加上最多 ±0.85 的 logit 修正。灯色读取原始通道，地形分类损失不反传到修正头。 | [JointFusedV5](research/train.py#L350) |
| 同一条横向边缘可能是上路缘，也可能是下路缘 | **近远带方向差分**。在整图特征上分别汇总脚前和前方区域，保留两者及“远减近”的差值。训练时用语义掩码推断路缘朝向，推理时只需 RGB。 | [地形头](research/train.py#L302) · [弱标签规则](research/weak_labels.py#L32) |
| 看不见楼梯时，如何避免直接报平地 | **地形证据与拒判**。平地有自己的训练样本。强高差证据会压低平地分数，类别分数不足或前两名相差不到 0.11 时返回未知。训练中对反向错判加重惩罚。 | [融合](research/train.py#L395) · [损失](research/train.py#L503) · [阈值](results/recipe.json) |

**用一条公开记录看懂拒判。** [训练侧测试记录第 64 行](results/test.jsonl#L64)中，平地得分 0.59307，上路缘得分 0.55679。平地超过了本类阈值 0.52，却只领先 0.03628，系统返回未知。这张图的代理标签恰好是平地。[拒判的收益与代价](docs/results.md#abstention)可以直接从保存的分数复算。

本项目的**创新主张限于上述组合与实现**。MobileNetV3、中心热图检测和隐状态混合均有研究先例，StateMixer 借鉴 EfficientViM，未实现标准 Mamba。[方法与文献](docs/method.md)列出具体差异。现有结果评价整个系统，尚无逐项消融支持单项增益或首创性结论。

## 一张图如何得到两个输出

```mermaid
flowchart LR
    A["RGB · 1280 × 720"] --> B["整图等比缩放与补边"]
    A --> C["三条竖带各取一处颜色峰值"]
    C --> D["3 个 192 × 192 局部窗口"]
    B --> E["4 个视图批处理<br/>共享检测器"]
    D --> E
    E --> F["全部视图<br/>红绿证据与冲突处理"]
    E --> G["仅整图<br/>楼梯热图修正 + 近远带差分"]
    F --> H["signal"]
    G --> I["terrain"]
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

下载[当前源码 ZIP](https://github.com/YZQForest/StepSignal/archive/refs/heads/main.zip) 解压后，进入含有 `stepsignal.py` 的目录。使用 Git 的读者可执行以下两行。

```bash
git clone https://github.com/YZQForest/StepSignal.git
cd StepSignal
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

两张合成图的预期输出如下，最后一行另打印模型摘要和运行库版本。[查看双系统检查记录](https://github.com/YZQForest/StepSignal/actions/runs/50603167429)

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
