"""Export a new research graph separately from the published artifact."""

import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CANDIDATE = "candidate.onnx"


class DemoStepSignal(nn.Module):
    """720p 单文件封装：四视图共享骨干（整图判地形，整图+三局部窗视图内去噪判行人红绿灯）。"""

    def __init__(self, net: nn.Module, thresholds: list, margin: float):
        super().__init__()
        self.net = net
        self.register_buffer("axis", torch.arange(192, dtype=torch.int64))
        self.register_buffer("offset", torch.tensor([10, 430, 850], dtype=torch.int64))
        self.register_buffer(
            "terrain_thresholds", torch.tensor(thresholds, dtype=torch.float32)
        )
        self.register_buffer(
            "terrain_margin", torch.tensor(float(margin), dtype=torch.float32)
        )

    def forward(self, image: torch.Tensor):
        x = image.float().permute(0, 3, 1, 2) / 255.0
        full = F.pad(
            F.interpolate(x, size=(180, 320), mode="bilinear", align_corners=False),
            (0, 0, 70, 70),
            value=114.0 / 255.0,
        )

        red = x[:, 0:1] - torch.maximum(x[:, 1:2], x[:, 2:3])
        green = x[:, 1:2] - torch.maximum(x[:, 0:1], 0.45 * x[:, 2:3])
        strength = F.avg_pool2d(torch.maximum(red, green).relu(), 7, 1, 3)
        strips = (
            strength[:, :, 0:600, 10:1270]
            .reshape(600, 3, 420)
            .permute(1, 0, 2)
            .reshape(3, -1)
        )
        value, index = strips.max(dim=1)
        xx = (index % 420 + self.offset - 96).clamp(0, 1280 - 192)
        yy = (torch.div(index, 420, rounding_mode="floor") - 96).clamp(0, 720 - 192)
        ids = (
            (yy[:, None, None] + self.axis[None, :, None]) * 1280
            + xx[:, None, None]
            + self.axis[None, None, :]
        )
        views = (
            x.reshape(3, -1)
            .index_select(1, ids.reshape(-1))
            .reshape(3, 3, 192, 192)
            .permute(1, 0, 2, 3)
        )
        views = F.interpolate(
            views, size=(320, 320), mode="bilinear", align_corners=False
        )

        raw_logits, _, _, fused_scores = self.net(torch.cat([full, views], dim=0))

        # 1. 地形输出：仅用整图（索引 0），720p 对齐开放集双专家得分解码 0..5
        sc0 = fused_scores[0:1]  # [1, 5]
        top_vals, top_idx = torch.topk(sc0, k=2, dim=1)
        p1 = top_vals[:, 0]
        p2 = top_vals[:, 1]
        cls1 = top_idx[:, 0]
        cls_thresh = self.terrain_thresholds.index_select(0, cls1)
        accept = (p1 >= cls_thresh) & ((p1 - p2) >= self.terrain_margin)
        terrain = torch.where(accept, cls1 + 1, torch.zeros_like(cls1)).long()

        #    防止某局部废窗口的红绿双弱糊响应(如 r=0.38, g=0.36)污染另一清晰窗口的高置信灯色。
        lights = raw_logits[:, 2:4].sigmoid().flatten(2).amax(2)  # [4, 2] -> (r_v, g_v)
        valid_view = torch.cat(
            [torch.ones_like(value[:1]), (value >= 0.08).float()]
        )  # [4]
        rv = lights[:, 0] * valid_view
        gv = lights[:, 1] * valid_view

        view_clear_red = (rv >= 0.42) & (gv < 0.38) & ((rv - gv) >= 0.16)
        view_clear_green = (gv >= 0.48) & (rv < 0.28) & ((gv - rv) >= 0.22)
        view_ambig = (
            ((rv >= 0.34) | (gv >= 0.36)) & (~view_clear_red) & (~view_clear_green)
        )

        has_red = view_clear_red.long().sum(dim=0, keepdim=True) > 0
        has_green = view_clear_green.long().sum(dim=0, keepdim=True) > 0
        has_ambig = view_ambig.long().sum(dim=0, keepdim=True) > 0

        # 同时出现清晰红灯与清晰绿灯 -> 严格报 3（冲突）；否则仅单一清晰颜色时输出 1 或 2；仅模糊响应输出 3
        red_ok = has_red & (~has_green)
        green_ok = has_green & (~has_red)
        conflict = (has_red & has_green) | ((~has_red) & (~has_green) & has_ambig)
        signal = red_ok.long() + 2 * green_ok.long() + 3 * conflict.long()
        return signal, terrain


@torch.no_grad()
def export_fused(
    net: nn.Module, thresholds: list, margin: float, sample_paths: list, out_dir: Path
):
    """导出标准单文件 opset 17 ONNX 并在 CPU 逐图核对 PyTorch 与 ONNX Runtime 整数一致性。"""
    import onnx
    import onnxruntime as ort

    wrapper = DemoStepSignal(net.cpu().eval(), thresholds, margin).eval()
    kwargs = {}
    sig = inspect.signature(torch.onnx.export).parameters
    if "dynamo" in sig:
        kwargs["dynamo"] = False
    if "external_data" in sig:
        kwargs["external_data"] = False

    local_name = str(out_dir / "candidate.tmp.onnx")
    dummy = torch.zeros((1, 720, 1280, 3), dtype=torch.uint8)
    torch.set_num_threads(2)
    torch.onnx.export(
        wrapper,
        (dummy,),
        local_name,
        input_names=["image"],
        output_names=["signal", "terrain"],
        opset_version=17,
        **kwargs,
    )

    model_proto = onnx.load(local_name, load_external_data=False)
    onnx.checker.check_model(model_proto, full_check=True)
    if any(
        t.data_location == onnx.TensorProto.EXTERNAL
        for t in model_proto.graph.initializer
    ):
        raise ValueError("ONNX 包含外部权重，不满足单文件交付约束")
    if any(n.domain not in ("", "ai.onnx") for n in model_proto.graph.node):
        raise ValueError("ONNX 包含非标准自定义算子")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        Path(local_name).read_bytes(),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    inputs = session.get_inputs()
    if (
        len(inputs) != 1
        or inputs[0].name != "image"
        or inputs[0].type != "tensor(uint8)"
        or inputs[0].shape != [1, 720, 1280, 3]
    ):
        raise ValueError(f"输入规格异常: {[(i.name, i.type, i.shape) for i in inputs]}")
    outputs = [(o.name, o.type, o.shape) for o in session.get_outputs()]
    if outputs != [("signal", "tensor(int64)", [1]), ("terrain", "tensor(int64)", [1])]:
        raise ValueError(f"输出规格异常: {outputs}")

    checks = []

    def _compare(tensor_uint8: torch.Tensor, tag: str):
        pt_out = [int(t.item()) for t in wrapper(tensor_uint8)]
        ort_out = [
            int(t.item()) for t in session.run(None, {"image": tensor_uint8.numpy()})
        ]
        checks.append({"sample": tag, "pytorch": pt_out, "onnx": ort_out})
        if (
            pt_out != ort_out
            or ort_out[0] not in range(4)
            or ort_out[1] not in range(6)
        ):
            raise ValueError(
                f"整数一致性或值域校验失败: {tag} pt={pt_out} ort={ort_out}"
            )

    _compare(dummy, "black")
    _compare(torch.full_like(dummy, 255), "white")

    for p in sample_paths:
        pic = cv2.imread(str(p))
        if pic is None:
            continue
        h, w = pic.shape[:2]
        scale = min(1280.0 / w, 720.0 / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        canvas = np.full((720, 1280, 3), 114, np.uint8)
        top, left = (720 - nh) // 2, (1280 - nw) // 2
        canvas[top : top + nh, left : left + nw] = cv2.resize(pic, (nw, nh))[:, :, ::-1]
        _compare(torch.from_numpy(canvas[None]), p.name)

    export_report = {
        "architecture": "StepSignal-v5.1",
        "onnx": onnx.__version__,
        "ort": ort.__version__,
        "opset": 17,
        "provider": "CPU",
        "passed": True,
        "terrain_value_range": "0..5",
        "checks": checks,
        "scope": "CPU 整数一致性核验，未验证部署性能",
    }
    (out_dir / "export_fused.json").write_text(
        json.dumps(export_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    dst = out_dir / CANDIDATE
    tmp = out_dir / "candidate.onnx.part"
    Path(local_name).replace(tmp)
    tmp.replace(dst)
    return export_report
