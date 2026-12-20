# 复现指南

[首页](../README.md) · [算法](method.md) · [评估](results.md) · [数据来源与授权](../THIRD_PARTY.md)

所有命令从仓库根目录执行。下载模型和核对已保存记录不需要 CUDA。数据回放与重训由研究者自行选择，自动化流程只做黑、白两张合成图的加载检查。

## 1. 固定版本和核算记录

```bash
git clone --branch v5.1.0 https://github.com/YZQForest/StepSignal.git
cd StepSignal
python tools/audit.py
```

这一步只读文件，不导入推理框架。校验 [SHA256SUMS](../SHA256SUMS) 后，按样本编号复核划分、选模、类别阈值、分差、AUC 和混淆矩阵。预期看到第 28 轮被选中，训练侧测试 Argmax 为 87/131，ONNX 作答 95 张，其中正确 77 张。存档中只有最终图的汇总计数，逐张整数输出需重新回放。

建议建立 Python 3.12 虚拟环境。以下示例使用 Linux shell，Windows 使用 PowerShell 的 `.venv\Scripts\Activate.ps1` 激活。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python stepsignal.py --smoke
```

黑图和白图均预期输出 `signal=0 terrain=0`。这一检查仅涵盖模型完整性、输入输出和两张合成图。

## 2. 恢复公开数据

先阅读原始来源条款。下载原版压缩包，不解压和重新命名其内部路径。下载服务可能要求登录或确认条款，这时使用 [Mendeley v2](https://data.mendeley.com/datasets/7m97gp4yz9/2) 与 [Kaggle v3](https://www.kaggle.com/datasets/yesangwoo/pedestrian-traffic-light-detection-dataset/versions/3) 的数据集页面，将两个文件按以下名称保存。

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

**两条路径任选一条**。仅回放时使用第一条，需要训练时使用第二条。输出目录必须是新目录，缓存可以复用。

```bash
python research/prepare.py --archives downloads --out workspace --evaluation-only
```

```bash
python research/prepare.py --archives downloads --out workspace --verify-masks
```

完整模式会建立阶段 A 的 `manifest.jsonl` 和阶段 B 的 `manifest_fused.jsonl`。可选的 `--verify-masks` 重新读取分割图、使用 R 通道语义 ID 复算代理标签。省略它仍会校验 RGB 原图摘要。若网络失败，可换新输出目录重试。若某张图内容不匹配，先核对来源版本和缓存，不应绕过摘要。数据源持续可用性由原发布方决定。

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

## 3. 回放发布权重

```bash
python research/benchmark.py --data workspace --output replay.json
python tools/compare.py replay.json
```

对照[归档结果](../results/benchmark.json)时，优先比较两组地形混淆矩阵、灯色计数及压力图输出。验证灯图 161 个窗口对应 160 张去重原图，测试 125 个窗口对应 125 张原图。回放脚本另测 10 次黑图 CPU 耗时，时间不作为数值复现条件。默认使用 CPU 依赖。记录运行时版本、执行提供程序、环境与任何差异。建议在新环境执行 `python -m pip freeze > runs-environment.txt` 留存依赖。

<a id="train"></a>
## 4. 重新训练并导出候选模型

需 Linux、CUDA GPU 和完整模式的数据。以下给出一组可安装的重建环境建议，需选择驱动兼容的 PyTorch 轮子。它与历史训练环境有差异。归档阶段 B 为 NVIDIA L4，PyTorch 版本字符串见 [recipe.json](../results/recipe.json)。本次开源整理没有重跑完整训练。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r research/requirements.txt
python research/pretrain.py --data workspace --run runs/base --recipe joint22 --epochs 55 --batch 16 --size 320 --workers 2 --seed 42 --fp32
python research/train.py --data workspace --base runs/base/best.pt --out runs/fused
python research/benchmark.py --data workspace --model runs/fused/candidate.onnx --output replay-candidate.json
```

1. **基础检测器**。脚本自动获取 MobileNetV3-Small 的 ImageNet 初始化。使用四类中心点监督和 DIoU 辅助项，AdamW 主干学习率 0.0002，其余 0.001，余弦退火。按验证 mAP50–95 保存 `best.pt`。历史运行第 34 轮被选中，重训应按当次验证结果选模。恢复阶段 A 时使用原参数追加 `--resume`。
2. **地形适配**。冻结检测器，不加载历史修正头。种子 42，FP32，批量 24，共 28 轮。修正头和上下文头学习率分别为 0.0012、0.0016，AdamW 权重衰减 0.015，余弦退火。五类有标签样本依次为 200、173、98、47、54。各类按频次倒数有放回采样。另生成 round(572 × 0.58) 个背景槽位，实际背景抽样权重占比为 1.15 / 6.15，约 18.7%。
3. **验证和导出**。阶段 B 先锁定选模结果和阈值，再评估测试集。输出 `best_heads.pt`、`history_fused.jsonl`、`policy_fused.json`、`RESULT_FUSED.json`、`export_fused.json` 和 `candidate.onnx`。导出时检查标准算子、单文件、输出类型及少量样本的整数一致性。新输出保存在 `runs/`，不覆盖正式文件。

## 5. 哪些内容可以复现

可直接核对冻结权重、样本映射、历史选模与指标。原始中间权重和第三方图片未发布，重训从公开的 ImageNet 初始化开始。阶段 A 由保留的基础实现与加权损失整理，阶段 B 保留融合和导出计算逻辑。历史清单和基础检查点摘要只用于来源追踪，重新生成的清单改过路径和字段，文件摘要会不同。固定种子也无法消除 CUDA、编解码器、库版本和浮点运算顺序差异。精确复现推理请使用发布权重，报告重训时单独列明新模型的摘要和指标。
