# Scene CV – Steps and Traffic Lights

[中文](../README.md) · [Single-file ONNX](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/releases/download/v5.1.0/stepsignal-v5.1.onnx) · [Reproduction commands](reproduce.md) · [Licenses](../THIRD_PARTY.md)

Scene CV extracts two independent observations from one RGB image. Three color-guided crops preserve small pedestrian lights. A full-frame view retains terrain context. All four views run through a shared detector in one ONNX call. A bounded logit correction and near/far pooled features target stair and curb direction. The decision layer can abstain. No component has been isolated in a controlled ablation here.

**Research use only. Never infer permission to cross or walk from these predictions.** The model does not associate lights with crossings, measure heights or certify clear ground.

## What this project contributes

- **Scale selection inside the graph.** Each of three image bands supplies one color peak. Only the full-frame view contributes to terrain decisions.
- **Bounded stair correction.** Stage B freezes the detector. It adds up to ±0.85 to the two stair logits and leaves the light channels intact.
- **Directional context.** A far-minus-near feature complements pooled regions. Curb labels come from semantic masks, with RGB alone at inference.
- **Abstention.** Flat ground is learned explicitly. Scores below the class threshold or a top-two gap below 0.11 yield unknown.

These are task-specific combinations of existing ideas. [Method and references](method.md) describes the design assumptions and proposed ablations.

### What the paired records show

On the same 52 held-out stair images, the frozen heatmaps and the adjusted heatmaps are read at the same 0.45 threshold. Downstairs correct predictions rose from 8/15 to 12/15. Upstairs accuracy moved from 26/37 to 25/37, with three additional reversals. The 1,850-parameter correction head targets the positive region peak, the opposite direction peak and the 16 hardest background responses. These are paired observations from one trained model, not independent ablations of the losses. [Audit the saved predictions](results.md#stairs) or read the [design history](evolution.md).

## Reproduction

Download [the v5.1.3 source archive](https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights/archive/refs/tags/v5.1.3.zip) or clone the repo. The project was previously called StepSignal. The Python API and the original v5.1 ONNX filename and bytes are unchanged. Run from the repository root with Python 3.12 in a virtual environment.

```bash
python tools/audit.py
python -m pip install -r requirements.txt
python stepsignal.py --smoke
# Optional, supply your own image
python stepsignal.py street.jpg
```

The offline audit uses only standard Python and archived data. Replaying on actual images requires downloading the external datasets. Black and white smoke inputs should both return (0, 0). The CLI handles RGB conversion and aspect-preserving padding. For direct inference use ONNX Runtime with `image` uint8 NHWC [1,720,1280,3] RGB in [0,255]. Two int64 [1] outputs follow.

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
