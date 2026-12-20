# Attribution and terms

## Scene CV – Steps and Traffic Lights

[MIT](LICENSE) covers original code and documentation. The released ONNX model, original index design, derived labels and evaluation records are offered under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) to the extent the contributors hold rights in them. Preserve all applicable upstream terms. No third-party license is replaced. No raw dataset images, original archives or separate pretrained checkpoints are included.

Suggested attribution for reuse of the model and derived material:

> Scene CV – Steps and Traffic Lights v5.1, YZQForest and contributors, https://github.com/YZQForest/Scene-CV-Steps-and-Traffic-Lights, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. See THIRD_PARTY.md for source credits.

Indicate your changes when redistributing modified material. Retain the applicable dataset credits below when reusing annotations or indices.

## Data sources

- Ashwini Gaikwad, Vinaya Gohokar and Rupali Kute. [Staircase Dataset, v2](https://data.mendeley.com/datasets/7m97gp4yz9/2), [DOI 10.17632/7m97gp4yz9.2](https://doi.org/10.17632/7m97gp4yz9.2). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected image references, converted XML boxes, remapped directions and assigned splits.
- Ye Sangwoo. [Pedestrian traffic light detection dataset, v3](https://www.kaggle.com/datasets/yesangwoo/pedestrian-traffic-light-detection-dataset/versions/3). The [Kaggle dataset metadata](https://www.kaggle.com/api/v1/datasets/view/yesangwoo/pedestrian-traffic-light-detection-dataset) lists MIT. [MIT notice](licenses/signal-dataset.txt). Indexed source images, selected crop windows, transformed boxes and derived image-level proxy labels. Consult the original source for rights in individual images.
- Sagar M. Waghmare, Kimberly Wilber, Dave Hawkey, Mikhail Sirotenko, Xuan Yang, Matthew Wilson, Stephanie Debats, Cattalyya Nuengsigkapian, Astuti Sharma, Lars Pandikow, Huisheng Wang and Hartwig Adam. [SANPO](https://google-research-datasets.github.io/sanpo_dataset/), real-world subset, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Selected session, camera and frame identifiers. Derived flat and curb direction proxy labels from semantic masks. The authors of SANPO did not supply these direction labels.

## Code and initialization

- MLVLab, [EfficientViM](https://github.com/mlvlab/EfficientViM). [MIT notice](licenses/EfficientViM.txt). The StateMixer in research/model.py adapts hidden-state mixing for a convolutional detection pyramid.
- PyTorch contributors, [torchvision](https://github.com/pytorch/vision). [BSD 3-Clause notice](licenses/torchvision.txt). Stage A uses MobileNetV3-Small and downloads [ImageNet initialization](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) separately. See the [torchvision model notice](https://github.com/pytorch/vision#models) and [ImageNet](https://www.image-net.org/) for applicable data and weight terms. The library license alone does not establish rights to all training content.

None of these sources endorses this model or its use in a safety-critical application.
