# 复现指南

[首页](../README.md) · [算法](method.md) · [评估](results.md) · [数据来源与授权](../THIRD_PARTY.md)

**先选要复现的结论。** 以下四条路径需要的材料不同。目录中的 `models/stepsignal-v5.1.onnx` 即正式权重，不用单独下载或执行训练。

| 目标 | 步骤 | 完成标志 |
|---|---|---|
| 检查历史数字 | 1 | 分数、标签和汇总表相互吻合 |
| 运行同一份 ONNX | 1，安装依赖，运行黑白图 | 两张图均返回 (0, 0) |
| 用公开原图回放 | 1 → 2 的轻量路径 → 3 | 输出逐图记录和差异报告 |
| 重建训练流程 | 1 → 2 的完整路径 → 4 | 导出单独的候选 ONNX，再记录其指标 |

<a id="offline"></a>
## 1. 下载代码并复核存档

以下命令使用 Linux shell 和 Python 3.12。Windows 推理见[快速开始](../README.md#quickstart)。从 ZIP 解压的读者可直接进入包含 `stepsignal.py` 的根目录，从 `python3.12 tools/audit.py` 开始。所有脚本都从根目录按文件路径调用。

```bash
git clone --branch v5.1.3 https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights.git
cd Scene-CV-Steps-and-Traffic-Lights
git rev-parse HEAD
python3.12 tools/audit.py
```

`v5.1.3` 固定更名后的源码、复现工具与说明。它和原始 `v5.1.0` 使用相同的模型文件。请记录代码提交号和模型 SHA-256，两者承担不同的版本标识作用。下载[本次源码 ZIP](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/archive/refs/tags/v5.1.3.zip)也能得到相同的文件。

核算工具只用标准库。它检查 [SHA256SUMS](../SHA256SUMS)，调用与数据准备共用的[清单构建逻辑](../research/cohort.py)，校验基础图像框、两个阶段的划分、原图去重、历史排序和整数混淆矩阵。另外会联合 [103 条楼梯判向记录](results.md#stairs) 核算修正前后发生的方向变化。保存的地形分数可重新计算 AUC、阈值和分差。关键行应为

```text
Index OK: stage A 880/212/177, stage B 572/278/256 (train/val/test)
Selected epoch 28 eligible under maturity preference 0
test saved scores: macro AUC 0.865660, argmax 87/131, accepted 97, correct 77
test ONNX matrix: correct 77/131, when decided 77/95
```

末尾的 0 表示没有轮次达到选模规则中平地正确率 55% 的偏好，详见[选模说明](results.md)。核算过程不调用模型。历史最终图只保存了汇总，新回放会保留逐图输出。

### 准备推理和数据依赖

若只核对记录，到此即可。后续命令假定虚拟环境已激活。若已按首页创建环境，直接激活即可。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python stepsignal.py --smoke
```

黑图和白图均预期输出 `signal=0 terrain=0`。此检查只覆盖文件完整性、接口和两张合成图。

## 2. 恢复公开数据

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

网站重新封装可能改变外层摘要。[prepare.py](../research/prepare.py) 对实际读取的每个原图成员进行 SHA-256 核对。第三个来源 [SANPO Real](https://google-research-datasets.github.io/sanpo_dataset/) 由脚本按清单下载相应的左目 PNG 并缓存至 `downloads/sanpo/`。无需私人网盘和 API 密钥。

**仅回放**。准备 534 条阶段 B 记录，其中 248 条带地形标签、286 条为灯图窗口。仅拉取 145 张 SANPO 原图，不生成阶段 A 训练清单。

```bash
python research/prepare.py --archives downloads --out workspace-eval --evaluation-only
```

**完整重训**。准备 1,269 条阶段 A 记录和 1,106 条阶段 B 记录。该目录也可用于回放。两条路径使用不同输出目录，已下载的原图可以复用。

```bash
python research/prepare.py --archives downloads --out workspace --verify-masks
```

完整模式会建立阶段 A 的 `manifest.jsonl` 和阶段 B 的 `manifest_fused.jsonl`。可选的 `--verify-masks` 重新读取分割图、使用 R 通道语义 ID 复算代理标签。省略它仍会校验 RGB 原图摘要。脚本会检查生成清单和文件是否齐全，最后打印 `Stage B records 534` 或 `Stage B records 1106` 以及工作目录。若网络失败，可换新输出目录重试。若某张图内容不匹配，先核对来源版本和缓存，不应绕过摘要。数据源持续可用性由原发布方决定。

### 数据索引

- [sources.jsonl](../data/sources.jsonl) 按阶段 A 的顺序列出 1,269 条记录。每行含公开压缩包成员路径、原图摘要、分组、划分、`[x,y,w,h]` 裁剪框和裁剪内的 `[class,x1,y1,x2,y2]` 目标。检测类别 0–3 分别为上楼、下楼、红灯、绿灯。空框列表为负窗口。楼梯 XML 框已转换，灯图提供固定裁剪位置和筛选后的框。
- [selection.jsonl](../data/selection.jsonl) 按阶段 B 的顺序列出 1,106 条记录。行号和 `source_row` 均从 0 开始。后者引用阶段 A 的记录。其余行用 SANPO 会话、相机、帧号定位原图，含地形标签。楼梯按首框方向映射到地形 2 或 3。灯图只做回归检查，不参与阶段 B 梯度更新。
- 阶段 A 和灯图裁剪使用 JPEG 质量 97。SANPO 和信号灯原图缓存为质量 95。公开索引省去历史绝对路径和私有缓存名。相同原图哈希与同一分组不得跨划分。此检查不能排除不同哈希的近重复或采集域偏差。

| 阶段 | 划分 | 楼梯 | 信号灯窗口 | SANPO | 合计 |
|---|---|---:|---:|---:|---:|
| A | 训练 | 271 | 609 | 0 | 880 |
| A | 验证 | 51 | 161 | 0 | 212 |
| A | 测试 | 52 | 125 | 0 | 177 |
| B | 训练 | 271 | 0 | 301 | 572 |
| B | 验证 | 51 | 161 | 66 | 278 |
| B | 测试 | 52 | 125 | 79 | 256 |

阶段 B 共使用 446 张 SANPO 帧，胸前 372 张、头戴 74 张。[弱标签规则](../research/weak_labels.py)检查近处与远处的道路、人行道比例和路缘线方向。近为道路、远为人行道时推定上路缘，反向推定下路缘。平地要求中央地面区域中可行走类别占比至少 75%，并限制障碍物等类别。真实高度、坡道和无障碍切口均可能使这些假设失效。

<a id="replay"></a>
## 3. 回放发布权重

以下使用轻量目录。若已按完整路径准备，将 `workspace-eval` 换成 `workspace`。建议先回放正式权重，再开始重训，避免把数据差异和训练差异混在一起。

```bash
python research/benchmark.py --data workspace-eval --output replay.json
python tools/compare.py replay.json
```

回放前会按行比对冻结清单，检查图片是否存在。完成后打开 `replay.json`。其中 `runtime` 记录依赖版本，`observations.val` 和 `observations.test` 下的 `terrain`、`signal_crop_720p`、`signal_full_720p` 分别给出每张图的预测和可用标签，`observations.stress` 保存 36 条压力输入的输出。图像路径相对于数据工作目录。

`tools/compare.py` 对比权重摘要、长度、接口状态、两组汇总表和压力图计数。退出码 0 表示上述字段全部相符。出现差异时会列出 JSON 字段路径和期望值、实际值。历史存档没有完整的逐图输出，相同汇总无法证明每张图都相同。该命令仅针对正式权重，候选模型请独立报告结果。

对照[归档结果](../results/benchmark.json)时，优先比较两组地形混淆矩阵、灯色计数及压力图输出。验证灯图 161 个窗口对应 160 张去重原图，测试 125 个窗口对应 125 张原图。回放脚本另测 10 次黑图 CPU 耗时，时间不作为数值复现条件。默认使用 CPU 依赖。记录运行时版本、执行提供程序、环境与任何差异。建议在新环境执行 `python -m pip freeze > runs-environment.txt` 留存依赖。

<a id="train"></a>
## 4. 重新训练并导出候选模型

需 Linux、CUDA GPU 和完整模式的数据。以下按 [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/#v280) 选用 CUDA 12.8 轮子，需核对驱动兼容性。它与历史训练环境有差异。归档阶段 B 为 NVIDIA L4，PyTorch 版本字符串见 [recipe.json](../results/recipe.json)。本次开源整理没有重跑完整训练。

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

## 5. 常见中断与处理

| 现象 | 处理方式 |
|---|---|
| ZIP 无法打开，或下载到 HTML | 从原站手动下载相同版本，保留内部路径。Kaggle 也可将 `www.kaggle.com/api/v1` 换为 `api.kaggle.com/v1`，保留版本参数。 |
| 网络中断后输出目录已存在 | 保留 `downloads/`，换一个新的 `--out`，后续命令同步改 `--data`。只有完成数据准备后才会写清单。 |
| 原图 SHA-256 不符 | 核对文件路径、版本和下载是否完整。不要直接修改索引中的摘要。 |
| 找不到 `manifest.jsonl` | 轻量回放目录仅有 `manifest_fused.jsonl`。训练需要完整路径。 |
| `FileExistsError` 指向结果路径 | 回放与阶段 B 均要求新目标。更换 `--output` 文件名或 `--out` 目录。 |
| 汇总对比出现差异 | 保存两份报告，先检查权重身份、图像版本、OpenCV 和 ONNX Runtime 版本、执行提供程序，再定位具体类别与计数。 |

## 6. 哪些内容可以复现

可直接核对冻结权重、样本映射、历史选模与指标。原始中间权重和第三方图片未发布，重训从公开的 ImageNet 初始化开始。阶段 A 由保留的基础实现与加权损失整理，阶段 B 保留融合和导出计算逻辑。历史清单和基础检查点摘要只用于来源追踪，重新生成的清单改过路径和字段，文件摘要会不同。固定种子也无法消除 CUDA、编解码器、库版本和浮点运算顺序差异。精确复现推理请使用发布权重，报告重训时单独列明新模型的摘要和指标。
