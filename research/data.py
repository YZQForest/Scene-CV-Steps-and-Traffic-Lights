import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from model import STRIDE
from torch.utils.data import Dataset


def read_manifest(root):
    root = Path(root).resolve()
    rows = []
    groups = {}
    seen = {}
    for line in (root / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        s = r["split"]
        p = (root / r["image"]).resolve()
        if (
            not p.is_relative_to(root)
            or not p.is_file()
            or s not in ("train", "val", "test")
        ):
            raise ValueError(r["image"])
        if groups.setdefault(r["group"], s) != s or p in seen:
            raise ValueError("Repeated file or group leakage: " + str(p))
        seen[p] = s
        rows.append(r)
    return rows


def make_targets(boxes, size):
    side = size // STRIDE
    heat = np.zeros((4, side, side), np.float32)
    reg = np.zeros((4, side, side), np.float32)
    mask = np.zeros((1, side, side), np.float32)
    for cls, x1, y1, x2, y2 in boxes:
        cls = int(cls)
        u, v = (x1 + x2) / (2 * STRIDE), (y1 + y2) / (2 * STRIDE)
        w, h = (x2 - x1) / STRIDE, (y2 - y1) / STRIDE
        i, j = int(u), int(v)
        if w <= 0 or h <= 0 or not (0 <= i < side and 0 <= j < side):
            raise ValueError("Bad target")
        if mask[0, j, i]:
            raise ValueError(
                "Shared geometry collision at stride 4. Inspect annotations."
            )
        radius = max(1, min(12, int(min(w, h) * 0.22)))
        left, right = max(0, i - radius), min(side, i + radius + 1)
        top, bottom = max(0, j - radius), min(side, j + radius + 1)
        yy, xx = np.ogrid[top:bottom, left:right]
        g = np.exp(-((yy - j) ** 2 + (xx - i) ** 2) / (2 * ((2 * radius + 1) / 6) ** 2))
        region = heat[cls, top:bottom, left:right]
        np.maximum(region, g, out=region)
        reg[:, j, i] = [u - i, v - j, np.log(w), np.log(h)]
        mask[:, j, i] = 1
    return tuple(torch.from_numpy(a) for a in (heat, reg, mask))


class Scenes(Dataset):
    def __init__(self, root, rows, split, size):
        self.root = Path(root)
        self.rows = [r for r in rows if r["split"] == split]
        self.size = size
        self.aug = split == "train"
        if not self.rows:
            raise ValueError("Empty split " + split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        img = cv2.imread(str(self.root / row["image"]))
        if img is None:
            raise OSError(row["image"])
        h, w = img.shape[:2]
        boxes = np.array(row["boxes"], np.float32).reshape(-1, 5)
        for cls, a, b, c, d in boxes:
            if not (cls in range(4) and 0 <= a < c <= w and 0 <= b < d <= h):
                raise ValueError(row["image"])
        # Center square images at inference. Training varies scale and offset without removing any label.
        size = self.size
        scale = size / max(h, w) * (random.uniform(0.65, 1.0) if self.aug else 1.0)
        W, H = max(1, round(w * scale)), max(1, round(h * scale))
        left = random.randint(0, size - W) if self.aug else (size - W) // 2
        top = random.randint(0, size - H) if self.aug else (size - H) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[top : top + H, left : left + W] = cv2.resize(img, (W, H))
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * W / w + left
        boxes[:, [2, 4]] = boxes[:, [2, 4]] * H / h + top
        if self.aug:
            if random.random() < 0.5:
                canvas = canvas[:, ::-1]
                boxes[:, [1, 3]] = size - boxes[:, [3, 1]]
            if random.random() < 0.2:
                canvas = cv2.GaussianBlur(canvas, (3, 3), 0.65)
            canvas = np.clip(
                canvas.astype(np.float32) * random.uniform(0.78, 1.17)
                + random.uniform(-12, 12),
                0,
                255,
            )
        x = (
            torch.from_numpy(
                np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
            ).float()
            / 255
        )
        if self.aug:
            return (x, *make_targets(boxes, size))
        return x, boxes, row["image"]


def collate(batch):
    x, y, ids = zip(*batch)
    return torch.stack(x), list(y), list(ids)
