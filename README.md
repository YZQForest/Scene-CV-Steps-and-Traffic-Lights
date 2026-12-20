# StepSignal

[![ONNX smoke](https://github.com/YZQForest/StepSignal/actions/workflows/smoke.yml/badge.svg)](https://github.com/YZQForest/StepSignal/actions/workflows/smoke.yml)
[English](docs/english.md) · [下载 v5.1 ONNX](https://github.com/YZQForest/StepSignal/releases/download/v5.1.0/stepsignal-v5.1.onnx) · [方法与公式](docs/method.md) · [复现指南](docs/reproduce.md) · [结果与局限](docs/results.md)

**一张街景图，两个独立的观测值。** StepSignal 同时识别行人信号灯颜色和前方地形。交付物是一个 5,671,770 字节的 ONNX 文件，包含候选窗口选择、特征提取、融合与拒判。调用方只需准备一张 RGB 图像。

> [!WARNING]
> 本项目用于视觉研究和演示。绿灯只表示画面中的颜色证据，不能确定灯头对应哪条人行道。平地类别不能证明路径安全。**禁止据此发出过街或行走指令。**

## 为什么把两个任务放进同一张图

小信号灯在整图缩放时容易消失，楼梯和路缘却需要周围地面来判断方向。StepSignal 为两种尺度保留不同视野，再让它们共用一套特征提取参数。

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

本项目的设计贡献集中在三处。

- **把选窗放进 ONNX。** 每个水平位置区间只取一个候选，避免三个窗口都挤在同一处高亮物体上。一次会话调用内部有四个视图。
- **保留原灯色分支，单独修正楼梯方向。** 冻结检测器，在上、下楼热图上增加有界残差，再用脚前与前方特征之差补充方向信息。
- **把平地作为有监督类别。** 对楼梯与路缘的反向错误加权。证据弱或前两名太接近时返回未知，避免将未检出直接解释为平地。

[方法说明](docs/method.md) 区分已有模块、具体改动与仍待消融的假设。StateMixer 借鉴 EfficientViM 的隐状态混合思路，未实现标准 Mamba。

## 运行

建议使用独立的 Python 3.12 环境。Windows 与 Linux 均可使用下列命令。

```bash
git clone https://github.com/YZQForest/StepSignal.git
cd StepSignal
python -m pip install -r requirements.txt
python stepsignal.py --smoke
python stepsignal.py street.jpg
```

最后一行将 `street.jpg` 换成自己的图片。命令行工具会等比缩放、补灰边、检查权重摘要，输出 JSON。Python 调用时可复用会话。

```python
import cv2
from stepsignal import StepSignal

model = StepSignal()
rgb = cv2.cvtColor(cv2.imread("street.jpg"), cv2.COLOR_BGR2RGB)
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

## 三条复现路径

1. **仅核对记录**。运行 `python tools/audit.py`，只需标准库。可校验文件摘要、划分、28 轮选模、逐样本分数及混淆矩阵。
2. **回放发布的 ONNX**。按[数据准备步骤](docs/reproduce.md)下载原数据，运行 `research/benchmark.py` 对照存档。
3. **从公开来源重建训练**。按[两阶段训练说明](docs/reproduce.md#train)运行。重训会另存候选模型，原始中间检查点未发布，无法保证逐字节一致。

## 授权

本项目原创代码按 [MIT](LICENSE) 发布。模型与自制索引、结果的可授权部分使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原始照片和第三方权重未随仓库分发。数据、算法来源及署名方式见 [THIRD_PARTY.md](THIRD_PARTY.md)。
