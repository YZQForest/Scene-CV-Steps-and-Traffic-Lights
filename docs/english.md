# StepSignal v5.1

[中文](../README.md) · [Single-file ONNX](https://github.com/YZQForest/StepSignal/releases/download/v5.1.0/stepsignal-v5.1.onnx) · [Reproduction commands](reproduce.md) · [Licenses](../THIRD_PARTY.md)

StepSignal extracts two independent observations from one RGB image. Three color-guided crops preserve small pedestrian lights. A full-frame view retains terrain context. All four views run through a shared detector in one ONNX call. A bounded logit correction and near/far pooled features target stair and curb direction. The decision layer can abstain. No component has been isolated in a controlled ablation here.

**Research use only. Never infer permission to cross or walk from these predictions.** The model does not associate lights with crossings, measure heights or certify clear ground.

From the repository root, using Python 3.12 in a virtual environment:

```bash
python -m pip install -r requirements.txt
python stepsignal.py --smoke
python stepsignal.py street.jpg
python tools/audit.py
```

The CLI handles RGB conversion and aspect-preserving padding. For direct inference use ONNX Runtime with `image` uint8 NHWC [1,720,1280,3] RGB in [0,255]. Two int64 [1] outputs follow.

| Value | signal | terrain |
|---|---|---|
| 0 | no signal response | unknown |
| 1 | red | flat |
| 2 | green | stairs up |
| 3 | conflict or uncertain | stairs down |
| 4 | — | curb up |
| 5 | — | curb down |

[Archived ONNX evaluation](../results/benchmark.json) shows 77/131 terrain samples correct, 36 abstentions and 18 wrong decisions. Full-frame light recall was 36/52 red and 43/65 green on the historical test split. The light labels are crop-derived proxies. Seven validation frames labeled red or empty yielded green. Terrain directions for curbs come from semantic masks. These cohorts do not establish performance on an independent street navigation task.

The [reproduction guide](reproduce.md) contains commands for fetching the two source archives, reconstructing the exact sample order with public SANPO frames, evaluating the graph and training on Linux CUDA. The original intermediate checkpoint is excluded. Retraining can produce different parameters. Use the pinned release to reproduce inference. GitHub Actions only checks loading and two synthetic inputs.
