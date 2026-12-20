"""Stage B. Frozen trunk, bounded spatial delta and five-class context head."""

import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from cohort import verify_workspace
from model import CLASSES, Detector
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from data import make_targets

ACTIVE_TERRAIN_IDS = (1, 2, 3, 4, 5)
ACTIVE_TERRAIN_NAMES = ("flat", "stairs_up", "stairs_down", "curb_up", "curb_down")
OPPOSITE_INDEX_MAP = {1: 2, 2: 1, 3: 4, 4: 3}

# v5.1 融合参数（五类加拒判地形：未知/平地/上楼/下楼/上路沿/下路沿）
DELTA_BOUND = 0.85
STAIR_SPATIAL_WEIGHT = 0.50
STAIR_CONTEXT_WEIGHT = 0.50
STAIR_SPATIAL_GATE = 0.34
FLAT_SUPPRESS_GATE = 0.46
CURB_FLAT_SUPPRESS_GATE = 0.72


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(out_dir: Path, name: str, data: dict) -> None:
    dst = out_dir / name
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(dst)


def preprocess_720p_aligned(
    img: np.ndarray, boxes: np.ndarray, size: int = 320, aug: bool = False
):
    """Approximate the geometry of the two-step resize in one interpolation."""
    h, w = img.shape[:2]
    boxes = boxes.copy()
    use_720p_path = (not aug) or (random.random() < 0.75)

    if use_720p_path:
        scale_720 = min(1280.0 / w, 720.0 / h)
        jitter = random.uniform(0.86, 1.0) if aug else 1.0
        nw720 = max(1, round(w * scale_720 * jitter))
        nh720 = max(1, round(h * scale_720 * jitter))
        left720 = random.randint(0, 1280 - nw720) if aug else (1280 - nw720) // 2
        top720 = random.randint(0, 720 - nh720) if aug else (720 - nh720) // 2

        nw = max(1, round(nw720 * 320.0 / 1280.0))
        nh = max(1, round(nh720 * 180.0 / 720.0))
        left = min(size - nw, max(0, round(left720 * 320.0 / 1280.0)))
        top = min(size - nh, max(0, 70 + round(top720 * 180.0 / 720.0)))

        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        if len(boxes):
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * (nw / float(w)) + left
            boxes[:, [2, 4]] = boxes[:, [2, 4]] * (nh / float(h)) + top
    else:
        if aug and len(boxes) == 0 and w > h * 1.25 and random.random() < 0.50:
            crop_w = random.randint(h, w)
            x0 = random.randint(0, w - crop_w)
            img = img[:, x0 : x0 + crop_w]
            h, w = img.shape[:2]

        scale = size / float(max(h, w)) * random.uniform(0.68, 1.0)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        left = random.randint(0, size - nw)
        top = random.randint(0, size - nh)
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[top : top + nh, left : left + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        if len(boxes):
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * (nw / float(w)) + left
            boxes[:, [2, 4]] = boxes[:, [2, 4]] * (nh / float(h)) + top

    if aug:
        if random.random() < 0.5:
            canvas = canvas[:, ::-1]
            if len(boxes):
                boxes[:, [1, 3]] = size - boxes[:, [3, 1]]
        if random.random() < 0.2:
            canvas = cv2.GaussianBlur(canvas, (3, 3), 0.65)
        alpha = random.uniform(0.80, 1.18)
        beta = random.uniform(-12.0, 12.0)
        canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(
            np.uint8
        )

    return canvas, boxes


def make_open_set_background_canvas(
    sanpo_train_paths: list, size: int = 320
) -> np.ndarray:
    """零泄漏开放集非地面/极端干扰负样本（全类标 0）。"""
    r = random.random()
    if sanpo_train_paths and r < 0.55:
        pic = cv2.imread(str(random.choice(sanpo_train_paths)))
        if pic is not None:
            h, w = pic.shape[:2]
            top_h = max(72, int(h * 0.40))
            crop_h = random.randint(max(56, top_h // 2), top_h)
            crop_w = random.randint(max(56, min(w, crop_h)), min(w, crop_h * 2))
            y0 = random.randint(0, max(0, top_h - crop_h))
            x0 = random.randint(0, max(0, w - crop_w))
            patch = pic[y0 : y0 + crop_h, x0 : x0 + crop_w]
            canvas, _ = preprocess_720p_aligned(
                patch, np.zeros((0, 5), np.float32), size=size, aug=True
            )
            return canvas

    mode = random.random()
    if mode < 0.28:
        val = random.choice([0, 255, 114, random.randint(0, 255)])
        canvas = np.full((size, size, 3), val, np.uint8)
    elif mode < 0.58:
        # 含全随机彩噪与纯色微噪，用于降低彩噪与天空被识别为平地的概率
        if random.random() < 0.5:
            canvas = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
        else:
            color = np.array([random.randint(0, 255) for _ in range(3)], dtype=np.uint8)
            canvas = np.broadcast_to(color, (size, size, 3)).copy()
            noise = np.random.normal(0, random.uniform(2.0, 22.0), (size, size, 3))
            canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    else:
        bg = random.randint(10, 190)
        canvas = np.full((size, size, 3), bg, np.uint8)
        for _ in range(random.randint(2, 5)):
            cx, cy = random.randint(15, size - 15), random.randint(15, size - 15)
            col = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255),
            )
            if random.random() < 0.55:
                cv2.circle(canvas, (cx, cy), random.randint(6, 32), col, -1)
            else:
                x2 = min(size - 1, cx + random.randint(15, 95))
                y2 = min(size - 1, cy + random.randint(4, 24))
                cv2.rectangle(canvas, (cx, cy), (x2, y2), col, -1)
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.9)
    return canvas


class FusedDatasetV5(Dataset):
    """五类加拒判 720p 对齐开放集数据集。"""

    def __init__(
        self,
        cache_root: Path,
        rows: list,
        split: str,
        size: int = 320,
        terrain_only: bool = True,
        bg_ratio: float = 0.0,
    ):
        self.root = cache_root
        self.rows = [
            r
            for r in rows
            if r["split"] == split and (r["has_terrain"] if terrain_only else True)
        ]
        self.size = size
        self.aug = split == "train"
        if not self.rows:
            raise ValueError(f"切分 {split} 为空")

        self.sanpo_train_paths = [
            self.root / r["image"]
            for r in self.rows
            if r["split"] == "train"
            and str(r.get("source", "")).startswith("google_sanpo_real")
        ]
        self.bg_count = (
            int(round(len(self.rows) * bg_ratio)) if self.aug and bg_ratio > 0 else 0
        )

    def __len__(self) -> int:
        return len(self.rows) + self.bg_count

    def __getitem__(self, idx: int):
        side = self.size // 4
        if idx >= len(self.rows):
            canvas = make_open_set_background_canvas(
                self.sanpo_train_paths, size=self.size
            )
            x = (
                torch.from_numpy(
                    np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
                ).float()
                / 255.0
            )
            return x, -2, 1, torch.zeros((2, side, side), dtype=torch.float32), 2, -1

        r = self.rows[idx]
        img = cv2.imread(str(self.root / r["image"]))
        if img is None:
            raise OSError(f"无法读取缓存图片: {r['image']}")

        raw_boxes = r.get("boxes", [])
        stair_boxes = [b for b in raw_boxes if int(b[0]) in (0, 1)]
        boxes_np = np.array(stair_boxes, np.float32).reshape(-1, 5)
        canvas, boxes_t = preprocess_720p_aligned(
            img, boxes_np, size=self.size, aug=self.aug
        )

        x = (
            torch.from_numpy(
                np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
            ).float()
            / 255.0
        )
        target = (
            int(r["terrain"]) - 1
            if r["has_terrain"] and 1 <= int(r["terrain"]) <= 5
            else -1
        )
        has_t = 1 if r["has_terrain"] else 0

        if len(boxes_t) > 0:
            boxes_t[:, [1, 3]] = np.clip(boxes_t[:, [1, 3]], 0.0, self.size - 1e-3)
            boxes_t[:, [2, 4]] = np.clip(boxes_t[:, [2, 4]], 0.0, self.size - 1e-3)
            valid_b = (boxes_t[:, 3] > boxes_t[:, 1] + 0.5) & (
                boxes_t[:, 4] > boxes_t[:, 2] + 0.5
            )
            boxes_t = boxes_t[valid_b]

        if len(boxes_t) > 0:
            heat, _, _ = make_targets(boxes_t.tolist(), self.size)
            heat2 = heat[:2]
            stair_box_mode = 1
        elif r["has_terrain"] and int(r["terrain"]) in (1, 4, 5):
            # SANPO 平地与上下路沿经掩码验证无楼梯，作为楼梯热图全零负样本
            heat2 = torch.zeros((2, side, side), dtype=torch.float32)
            stair_box_mode = 2
        else:
            heat2 = torch.zeros((2, side, side), dtype=torch.float32)
            stair_box_mode = 0

        return x, target, has_t, heat2, stair_box_mode, idx


class TerrainHeadOpenSetV5(nn.Module):
    """五类加拒判地形头：带脚前近远带差分（near / far / far - near）与局部最大池化（纯标准 ONNX opset 17）。"""

    def __init__(self, in_ch: int = 68, num_classes: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_ch, 64, kernel_size=3, stride=2, padding=1, bias=False
            ),  # 40x40
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),  # 20x20
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 10x10
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        # 特征拼接：
        # g(128) + quad(512) + near(128) + far(128) + (far-near)(128) + corridor_max(128) + stair_peaks(8) = 1160 维
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(128 * 9 + 8, 192),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(192, num_classes),
        )
        nn.init.constant_(self.classifier[-1].bias, -1.4)

    def forward(
        self,
        feat_80: torch.Tensor,
        raw_stair_prob: torch.Tensor,
        adj_stair_prob: torch.Tensor,
    ) -> torch.Tensor:
        x_in = torch.cat([feat_80, raw_stair_prob, adj_stair_prob], dim=1)
        f = self.stem(x_in)  # [B, 128, 10, 10]
        # 有效 720p 区域在行 [2:8]（避开上下灰边）
        g = F.avg_pool2d(
            f[:, :, 2:8, 0:10], kernel_size=(6, 10), stride=(6, 10)
        ).flatten(1)  # [B, 128]
        quad = F.avg_pool2d(
            f[:, :, 2:8, 0:10], kernel_size=(3, 5), stride=(3, 5)
        ).flatten(1)  # [B, 512]

        # 脚前近带 [6:8, 2:8]、前方远带 [4:6, 2:8] 及其方向过渡差分 (far - near)，辅助区分上下路沿与上下楼梯
        near = F.avg_pool2d(
            f[:, :, 6:8, 2:8], kernel_size=(2, 6), stride=(2, 6)
        ).flatten(1)  # [B, 128]
        far = F.avg_pool2d(
            f[:, :, 4:6, 2:8], kernel_size=(2, 6), stride=(2, 6)
        ).flatten(1)  # [B, 128]
        diff = far - near  # [B, 128]
        cmax = F.max_pool2d(
            f[:, :, 4:8, 2:8], kernel_size=(4, 6), stride=(4, 6)
        ).flatten(1)  # [B, 128]

        raw_gmax = F.max_pool2d(
            raw_stair_prob[:, :, 18:62, :], kernel_size=(44, 80), stride=(44, 80)
        ).flatten(1)
        adj_gmax = F.max_pool2d(
            adj_stair_prob[:, :, 18:62, :], kernel_size=(44, 80), stride=(44, 80)
        ).flatten(1)
        raw_cmax = F.max_pool2d(
            raw_stair_prob[:, :, 34:62, 14:66], kernel_size=(28, 52), stride=(28, 52)
        ).flatten(1)
        adj_cmax = F.max_pool2d(
            adj_stair_prob[:, :, 34:62, 14:66], kernel_size=(28, 52), stride=(28, 52)
        ).flatten(1)

        fused_vec = torch.cat(
            [g, quad, near, far, diff, cmax, raw_gmax, adj_gmax, raw_cmax, adj_cmax],
            dim=1,
        )
        return self.classifier(fused_vec)


class JointFusedV5(nn.Module):
    """冻结 底座 + 梯度解耦紧界 delta + v5 近远带差分五类加拒判地形头 + 双专家门控融合。"""

    def __init__(
        self, best_pt_path: Path, active_mask: list, delta_28_path: Path = None
    ):
        super().__init__()
        self.base = Detector()
        ck = torch.load(best_pt_path, map_location="cpu", weights_only=True)
        check(
            list(ck["classes"]) == list(CLASSES) and ck["size"] == 320,
            "基础权重元数据不匹配",
        )
        self.base.load_state_dict(ck["model"], strict=True)
        self.base.requires_grad_(False)
        self.base.eval()

        self.delta = nn.Sequential(
            nn.Conv2d(64, 24, 1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2, groups=24),
            nn.ReLU(),
            nn.Conv2d(24, 2, 1),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.delta_warm_started = False
        if delta_28_path is not None and delta_28_path.is_file():
            dck = torch.load(delta_28_path, map_location="cpu", weights_only=True)
            self.delta.load_state_dict(dck["delta"], strict=True)
            self.delta_warm_started = True

        self.terrain_head = TerrainHeadOpenSetV5(in_ch=68, num_classes=5)
        self.register_buffer(
            "active_mask_f",
            torch.tensor(
                [1.0 if ok else 0.0 for ok in active_mask], dtype=torch.float32
            ).view(1, 5),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def fuse_open_set_scores(
        self, adj_stair: torch.Tensor, terrain_logits: torch.Tensor
    ) -> torch.Tensor:
        """v5 五类加拒判开放集双专家门控融合（纯标准 opset 17 算子）。"""
        c_prob = torch.sigmoid(terrain_logits)  # [B, 5] -> flat, s_up, s_dn, c_up, c_dn
        s_peak = torch.sigmoid(adj_stair[:, :, 18:62, :]).flatten(2).amax(2)
        s_max = s_peak.amax(dim=1, keepdim=True)

        # 1. 上下楼梯：空间门控 0.34 + 双专家等权融合
        stair_gate = (s_max >= STAIR_SPATIAL_GATE).float()
        p_up = (
            STAIR_SPATIAL_WEIGHT * s_peak[:, 0:1]
            + STAIR_CONTEXT_WEIGHT * c_prob[:, 1:2]
        ) * stair_gate
        p_dn = (
            STAIR_SPATIAL_WEIGHT * s_peak[:, 1:2]
            + STAIR_CONTEXT_WEIGHT * c_prob[:, 2:3]
        ) * stair_gate

        # 2. 上下路沿：近远带差分开放集 Sigmoid 直接输出
        p_cup = c_prob[:, 3:4] * self.active_mask_f[:, 3:4]
        p_cdn = c_prob[:, 4:5] * self.active_mask_f[:, 4:5]
        curb_max = torch.maximum(p_cup, p_cdn)

        # 3. 平地阶跃防误杀：高置信楼梯或路沿出现时压零平地，否则保持平地原分
        p_flat = (
            c_prob[:, 0:1]
            * (s_max < FLAT_SUPPRESS_GATE).float()
            * (curb_max < CURB_FLAT_SUPPRESS_GATE).float()
        )

        scores = torch.cat([p_flat, p_up, p_dn, p_cup, p_cdn], dim=1)
        return scores * self.active_mask_f

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            feat = self.base.features(x)
            raw_center = self.base.center(feat)
        adj_stair = raw_center[:, :2] + DELTA_BOUND * torch.tanh(self.delta(feat))
        terrain_logits = self.terrain_head(
            feat, raw_center[:, :2].sigmoid(), adj_stair.detach().sigmoid()
        )
        fused_scores = self.fuse_open_set_scores(adj_stair, terrain_logits)
        return raw_center, adj_stair, terrain_logits, fused_scores


def loss_delta_v5(raw_center, adj_stair, heat2, stair_box_mode):
    """峰值监督 + Top-16 困难背景像素负抑制 + 锚定基础检测器。"""
    pos_m = stair_box_mode == 1
    neg_m = stair_box_mode == 2
    loss = adj_stair.sum() * 0.0

    if pos_m.any():
        raw_s = raw_center[pos_m, :2]
        adj_s = adj_stair[pos_m]
        h = heat2[pos_m]
        y = h.amax((2, 3)).argmax(1)
        idx = torch.arange(len(y), device=y.device)

        pos_mask = (h >= 0.35).float()
        pos_region_peak = adj_s.masked_fill(pos_mask < 0.5, -1e4)[idx, y].amax((1, 2))
        adj_peak = adj_s.amax((2, 3))
        opp_global_peak = adj_peak[idx, 1 - y]

        bg_mask = (h < 0.05).float()
        bg_vals = adj_s.masked_fill(bg_mask < 0.5, -1e4)[idx, y].flatten(1)
        bg_top16 = torch.topk(bg_vals, k=16, dim=1).values
        l_bg_hard = F.binary_cross_entropy_with_logits(
            bg_top16, torch.zeros_like(bg_top16)
        )

        pos_w = torch.where(y == 1, adj_s.new_tensor(1.45), adj_s.new_tensor(1.0))
        l_pos = (
            F.binary_cross_entropy_with_logits(
                pos_region_peak, torch.ones_like(pos_region_peak), reduction="none"
            )
            * pos_w
        ).mean()
        l_opp = (
            F.binary_cross_entropy_with_logits(
                opp_global_peak, torch.zeros_like(opp_global_peak), reduction="none"
            )
            * pos_w
        ).mean()
        l_dir = F.cross_entropy(adj_peak, y, weight=adj_s.new_tensor([1.0, 1.45]))
        l_anchor = (adj_s - raw_s).square().mean()
        loss = (
            loss
            + 1.05 * l_pos
            + 1.15 * l_opp
            + 0.45 * l_bg_hard
            + 0.85 * l_dir
            + 0.22 * l_anchor
        )

    if neg_m.any():
        adj_n = adj_stair[neg_m]
        raw_n = raw_center[neg_m, :2]
        top16_n = torch.topk(adj_n.flatten(2), k=16, dim=2).values
        l_neg_top = F.binary_cross_entropy_with_logits(
            top16_n, torch.zeros_like(top16_n)
        )
        l_anchor_n = (adj_n - raw_n).square().mean()
        loss = loss + 0.70 * l_neg_top + 0.20 * l_anchor_n

    return loss


def loss_terrain_openset_v5(terrain_logits, targets, has_terrain, active_mask_t):
    """五类加拒判开放集独立 BCE（均衡平地、上下楼梯、上下路沿召回 + 方向反转重罚 + 非地面抑噪）。"""
    valid = (has_terrain > 0) & ((targets >= 0) | (targets == -2))
    if not valid.any():
        return terrain_logits.sum() * 0.0

    lg = terrain_logits[valid]
    yt = targets[valid]
    bsz = lg.size(0)

    y_bin = torch.zeros((bsz, 5), dtype=torch.float32, device=lg.device)
    pos_rows = yt >= 0
    if pos_rows.any():
        y_bin[pos_rows, yt[pos_rows]] = 1.0

    pos_w = torch.tensor(
        [1.75, 1.50, 1.95, 1.75, 2.35], dtype=torch.float32, device=lg.device
    )
    bce_mat = F.binary_cross_entropy_with_logits(lg, y_bin, reduction="none")
    weight_mat = torch.ones_like(bce_mat)
    weight_mat = torch.where(y_bin > 0.5, pos_w.view(1, 5), weight_mat)

    bg_rows = yt == -2
    if bg_rows.any():
        weight_mat[bg_rows] = 2.15

    # 平地严防误报为上下路沿或上下楼梯
    flat_rows = yt == 0
    if flat_rows.any():
        weight_mat[flat_rows, 3] = 2.35
        weight_mat[flat_rows, 4] = 2.35

    for src_idx, opp_idx in OPPOSITE_INDEX_MAP.items():
        m = yt == src_idx
        if m.any():
            weight_mat[m, opp_idx] = 2.8

    # 真实高差（楼梯与上下路沿）严防误判平地
    hazard_rows = (yt == 1) | (yt == 2) | (yt == 3) | (yt == 4)
    if hazard_rows.any():
        weight_mat[hazard_rows, 0] = 2.5

    # 上下路沿与上下楼梯相互明确隔离
    curb_rows = (yt == 3) | (yt == 4)
    if curb_rows.any():
        weight_mat[curb_rows, 1] = 1.9
        weight_mat[curb_rows, 2] = 1.9

    mask = active_mask_t.view(1, 5)
    return (bce_mat * weight_mat * mask).sum() / (mask.sum() * bsz + 1e-6)


def decode_open_set(scores: list, thresholds: list, margin: float) -> int:
    order = sorted(range(5), key=lambda i: scores[i], reverse=True)
    top1, top2 = order[0], order[1]
    if scores[top1] >= thresholds[top1] and (scores[top1] - scores[top2]) >= margin:
        return top1 + 1
    return 0


@torch.inference_mode()
def evaluate_v5(
    net: JointFusedV5,
    cache_root: Path,
    rows: list,
    split: str,
    thresholds: list,
    margin: float,
):
    ds = FusedDatasetV5(
        cache_root, rows, split=split, size=320, terrain_only=False, bg_ratio=0.0
    )
    net.eval()
    preds = []

    for i in range(0, len(ds), 24):
        batch = [ds[j] for j in range(i, min(i + 24, len(ds)))]
        x = torch.stack([b[0] for b in batch]).cuda()
        raw, adj_stair, _, fused_scores = net(x)
        check(
            torch.isfinite(raw).all()
            and torch.isfinite(adj_stair).all()
            and torch.isfinite(fused_scores).all(),
            "推理出现非有限数值",
        )
        sc_list = fused_scores.cpu().tolist()
        raw_sig = raw[:, :2, 18:62, :].sigmoid().flatten(2).amax(2).cpu().tolist()
        adj_sig = adj_stair[:, :, 18:62, :].sigmoid().flatten(2).amax(2).cpu().tolist()

        for (_, _, _, _, _, row_idx), sc, rs, asig in zip(
            batch, sc_list, raw_sig, adj_sig
        ):
            r = ds.rows[row_idx]
            pred_t = decode_open_set(sc, thresholds, margin)
            base_stair = 0 if max(rs[0], rs[1]) < 0.45 else (2 if rs[0] >= rs[1] else 3)
            delta_stair = (
                0 if max(asig[0], asig[1]) < 0.45 else (2 if asig[0] >= asig[1] else 3)
            )
            preds.append(
                {
                    "image": r["image"],
                    "source": r["source"],
                    "has_terrain": r["has_terrain"],
                    "stair_reference": r.get("stair_reference", False),
                    "truth": int(r["terrain"]),
                    "pred": int(pred_t),
                    "base_stair": int(base_stair),
                    "delta_stair": int(delta_stair),
                    "scores": [round(float(v), 5) for v in sc],
                }
            )

    per_class = {}
    macro_terms = []
    for tid, name in zip(ACTIVE_TERRAIN_IDS, ACTIVE_TERRAIN_NAMES):
        sub = [p for p in preds if p["has_terrain"] and p["truth"] == tid]
        if not sub:
            per_class[name] = None
            continue
        correct = sum(p["pred"] == tid for p in sub)
        unknown = sum(p["pred"] == 0 for p in sub)
        opp_tid = OPPOSITE_INDEX_MAP.get(tid - 1, -99) + 1
        reversed_dir = sum(p["pred"] == opp_tid for p in sub) if opp_tid > 0 else 0
        other_wrong = len(sub) - correct - unknown - reversed_dir
        per_class[name] = {
            "n": len(sub),
            "correct": correct,
            "reversed_dir": reversed_dir,
            "other_wrong": other_wrong,
            "unknown": unknown,
            "acc": round(correct / len(sub), 4),
        }
        wrong_total = reversed_dir * 2.0 + other_wrong * 1.8
        macro_terms.append((correct - wrong_total) / len(sub))

    hist_stairs = [p for p in preds if p["stair_reference"] and p["has_terrain"]]
    hist_summary = None
    if hist_stairs:

        def _stair_mat(key):
            out = []
            for tid, opp in ((2, 3), (3, 2)):
                a = [p[key] for p in hist_stairs if p["truth"] == tid]
                out.append([a.count(tid), a.count(opp), a.count(0)])
            return out

        hist_summary = {
            "base_detector": _stair_mat("base_stair"),
            "delta_branch": _stair_mat("delta_stair"),
            "fused": _stair_mat("pred"),
        }

    flat_rows = [p for p in preds if p["has_terrain"] and p["truth"] == 1]
    flat_false_hazard = (
        sum(p["pred"] in (2, 3, 4, 5) for p in flat_rows) if flat_rows else None
    )

    stair_rows = [p for p in preds if p["has_terrain"] and p["truth"] in (2, 3)]
    stair_misclassified_flat = (
        sum(p["pred"] == 1 for p in stair_rows) if stair_rows else None
    )

    lamp_rows = [p for p in preds if not p["has_terrain"]]
    lamp_hazard_before = (
        sum(p["base_stair"] in (2, 3) for p in lamp_rows) if lamp_rows else None
    )
    lamp_hazard_after = (
        sum(p["pred"] in (2, 3, 4, 5) for p in lamp_rows) if lamp_rows else None
    )
    lamp_flat_after = sum(p["pred"] == 1 for p in lamp_rows) if lamp_rows else None

    summary = {
        "macro_score": round(sum(macro_terms) / max(len(macro_terms), 1), 5),
        "per_class": per_class,
        "historical_stairs_compare": hist_summary,
        "flat_n": len(flat_rows),
        "flat_false_hazard": flat_false_hazard,
        "stair_misclassified_flat": stair_misclassified_flat,
        "lamp_n": len(lamp_rows),
        "lamp_hazard_before": lamp_hazard_before,
        "lamp_hazard_after": lamp_hazard_after,
        "lamp_flat_after": lamp_flat_after,
    }
    return summary, preds


def main():
    check(torch.cuda.is_available(), "Linux CUDA required")
    out_dir = Path(os.environ["STEP_OUT"])
    cache_root = Path(os.environ["STEP_CACHE"])
    best_pt = Path(os.environ["STEP_BASE_PT"])
    delta_28_env = os.environ.get("STEP_DELTA28_PT", "").strip()
    delta_28_path = Path(delta_28_env) if delta_28_env else None
    manifest_path = out_dir / "manifest_fused.jsonl"
    check(manifest_path.is_file(), f"未找到 {manifest_path}，run prepare.py first")

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    all_rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_ds = FusedDatasetV5(
        cache_root, all_rows, split="train", size=320, terrain_only=True, bg_ratio=0.58
    )

    label_counts = Counter(int(r["terrain"]) - 1 for r in train_ds.rows)
    active_mask = [label_counts[i] > 0 for i in range(5)]
    active_indices = [i for i in range(5) if active_mask[i]]
    present_classes = [ACTIVE_TERRAIN_NAMES[i] for i in active_indices]
    missing_classes = [ACTIVE_TERRAIN_NAMES[i] for i in range(5) if not active_mask[i]]

    sample_weights = [1.0 / label_counts[int(r["terrain"]) - 1] for r in train_ds.rows]
    if train_ds.bg_count > 0:
        sample_weights.extend([1.15 / train_ds.bg_count] * train_ds.bg_count)

    steps_per_epoch = max(30, math.ceil(len(train_ds) / 24))
    sampler = WeightedRandomSampler(
        sample_weights, num_samples=steps_per_epoch * 24, replacement=True
    )
    dl = DataLoader(
        train_ds, batch_size=24, sampler=sampler, num_workers=2, pin_memory=True
    )

    epochs = int(os.environ.get("STEP_EPOCHS", "28"))
    # v5.1 均衡门槛：平地 0.52（配合 0.72 高置信路沿压制防误杀），上下楼梯 0.44，上下路沿 0.54（防平地与街景误报）
    thresholds = [0.52, 0.44, 0.44, 0.54, 0.54]
    margin = 0.11

    net = JointFusedV5(
        best_pt, active_mask=active_mask, delta_28_path=delta_28_path
    ).cuda()
    active_mask_t = torch.tensor(
        [1.0 if ok else 0.0 for ok in active_mask], dtype=torch.float32
    ).cuda()

    atomic_write_json(
        out_dir,
        "config_fused.json",
        {
            "architecture": "JointFusedV51_All6Terrain_Balanced",
            "device": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "seed": 42,
            "epochs": epochs,
            "batch_size": 24,
            "thresholds": dict(zip(ACTIVE_TERRAIN_NAMES, thresholds)),
            "margin": margin,
            "delta_bound": DELTA_BOUND,
            "stair_spatial_weight": STAIR_SPATIAL_WEIGHT,
            "stair_context_weight": STAIR_CONTEXT_WEIGHT,
            "stair_spatial_gate": STAIR_SPATIAL_GATE,
            "flat_suppress_gate": FLAT_SUPPRESS_GATE,
            "curb_flat_suppress_gate": CURB_FLAT_SUPPRESS_GATE,
            "open_set_bg_ratio": 0.58,
            "active_mask": active_mask,
            "present_classes": present_classes,
            "missing_classes": missing_classes,
            "train_counts": {
                ACTIVE_TERRAIN_NAMES[k]: v for k, v in sorted(label_counts.items())
            },
            "delta_28_warm_started": net.delta_warm_started,
            "base_pt_sha256": sha256_file(best_pt),
            "manifest_fused_sha256": sha256_file(manifest_path),
        },
    )

    delta_lr = 8e-4 if net.delta_warm_started else 1.2e-3
    opt = torch.optim.AdamW(
        [
            {"params": net.delta.parameters(), "lr": delta_lr, "weight_decay": 1.5e-2},
            {
                "params": net.terrain_head.parameters(),
                "lr": 1.6e-3,
                "weight_decay": 1.5e-2,
            },
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_key = None
    selected = None
    for ep in range(1, epochs + 1):
        net.train()
        total_loss = 0.0
        for x, y, has_t, heat2, sb_mode, _ in dl:
            opt.zero_grad(set_to_none=True)
            raw, adj_stair, t_logits, _ = net(x.cuda(non_blocking=True))
            l_delta = loss_delta_v5(
                raw,
                adj_stair,
                heat2.cuda(non_blocking=True),
                sb_mode.cuda(non_blocking=True),
            )
            l_terrain = loss_terrain_openset_v5(
                t_logits,
                y.cuda(non_blocking=True),
                has_t.cuda(non_blocking=True),
                active_mask_t,
            )
            loss = l_delta + 1.30 * l_terrain
            check(torch.isfinite(loss), f"第 {ep} 轮出现非有限损失")
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(net.delta.parameters()) + list(net.terrain_head.parameters()),
                3.0,
                error_if_nonfinite=True,
            )
            opt.step()
            total_loss += float(loss.item())
        sched.step()

        val_summary, val_preds = evaluate_v5(
            net, cache_root, all_rows, "val", thresholds, margin
        )
        row = {"epoch": ep, "loss": round(total_loss / len(dl), 5), **val_summary}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        with (out_dir / "history_fused.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

        # Lexicographic preferences, not hard admission criteria.
        flat_acc = (val_summary["per_class"].get("flat") or {}).get("acc", 1.0)
        curb_dn_ok = (val_summary["per_class"].get("curb_down") or {}).get("correct", 0)
        mature_epoch = ep >= 4 and flat_acc >= 0.55
        no_stair_as_flat = (val_summary["stair_misclassified_flat"] or 0) == 0
        lamp_reasonable = (val_summary["lamp_n"] == 0) or (
            (val_summary["lamp_hazard_after"] or 0) <= 14
        )
        rank_key = (
            mature_epoch,
            no_stair_as_flat,
            lamp_reasonable,
            round(val_summary["macro_score"] + 0.03 * curb_dn_ok, 5),
            -(val_summary["flat_false_hazard"] or 0),
            -(val_summary["lamp_hazard_after"] or 0),
        )
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            selected = row
            ckpt_path = out_dir / "best_heads.pt"
            tmp_ckpt = out_dir / "best_heads.pt.part"
            torch.save(
                {
                    "architecture": "JointFusedV5_All6Terrain_NearFarDiff",
                    "delta": net.delta.state_dict(),
                    "terrain_head": net.terrain_head.state_dict(),
                    "active_mask": active_mask,
                    "epoch": ep,
                    "thresholds": thresholds,
                    "margin": margin,
                    "delta_bound": DELTA_BOUND,
                    "stair_spatial_weight": STAIR_SPATIAL_WEIGHT,
                    "stair_context_weight": STAIR_CONTEXT_WEIGHT,
                    "stair_spatial_gate": STAIR_SPATIAL_GATE,
                    "flat_suppress_gate": FLAT_SUPPRESS_GATE,
                    "curb_flat_suppress_gate": CURB_FLAT_SUPPRESS_GATE,
                    "present_classes": present_classes,
                    "missing_classes": missing_classes,
                },
                tmp_ckpt,
            )
            tmp_ckpt.replace(ckpt_path)
            atomic_write_json(
                out_dir, "val_predictions_fused.json", {"predictions": val_preds}
            )

    policy = {
        "schema": "stepsignal.policy.fused.v5",
        "selected_val": selected,
        "thresholds": thresholds,
        "margin": margin,
        "stair_spatial_gate": STAIR_SPATIAL_GATE,
        "flat_suppress_gate": FLAT_SUPPRESS_GATE,
        "curb_flat_suppress_gate": CURB_FLAT_SUPPRESS_GATE,
        "active_mask": active_mask,
        "weights_sha256": sha256_file(out_dir / "best_heads.pt"),
        "frozen_before_test": True,
    }
    atomic_write_json(out_dir, "policy_fused.json", policy)
    policy_sha = sha256_file(out_dir / "policy_fused.json")

    ck_best = torch.load(
        out_dir / "best_heads.pt", map_location="cpu", weights_only=True
    )
    net.delta.load_state_dict(ck_best["delta"], strict=True)
    net.terrain_head.load_state_dict(ck_best["terrain_head"], strict=True)
    test_summary, test_preds = evaluate_v5(
        net, cache_root, all_rows, "test", thresholds, margin
    )
    atomic_write_json(
        out_dir, "test_predictions_fused.json", {"predictions": test_preds}
    )

    result = {
        "schema": "stepsignal.demo.fused.v5",
        "run_id": out_dir.name,
        "delta_28_warm_started": net.delta_warm_started,
        "present_classes": present_classes,
        "missing_classes": missing_classes,
        "val": selected,
        "test": test_summary,
        "policy_sha256": policy_sha,
        "signal_branch_frozen_24": True,
        "windows_verified": False,
        "crossing_authorized": False,
    }
    atomic_write_json(out_dir, "RESULT_FUSED.json", result)

    from export import CANDIDATE, export_fused

    sample_paths = []
    for tid in (1, 2, 3, 4, 5):
        cand = [
            cache_root / r["image"]
            for r in all_rows
            if r["split"] == "val" and r["has_terrain"] and r["terrain"] == tid
        ]
        if cand:
            sample_paths.append(cand[0])
            if len(cand) > 1:
                sample_paths.append(cand[-1])
    export_report = export_fused(net, thresholds, margin, sample_paths, out_dir)
    onnx_path = out_dir / CANDIDATE
    result["onnx_bytes"] = onnx_path.stat().st_size
    result["onnx_sha256"] = sha256_file(onnx_path)
    result["export_passed"] = bool(export_report["passed"])
    atomic_write_json(out_dir, "RESULT_FUSED.json", result)
    print(
        "TRAIN_AND_EXPORT_FUSED_V5_OK",
        json.dumps(result, ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or not torch.cuda.is_available():
        raise SystemExit("Linux CUDA required")
    if not args.base.is_file():
        raise FileNotFoundError(args.base)
    import shutil

    verify_workspace(args.data, training=True)
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(
        args.data / "manifest_fused.jsonl", args.out / "manifest_fused.jsonl"
    )
    os.environ.update(
        STEP_CACHE=str(args.data.resolve()),
        STEP_OUT=str(args.out.resolve()),
        STEP_BASE_PT=str(args.base.resolve()),
        STEP_EPOCHS="28",
        STEP_DELTA28_PT="",
    )
    main()
