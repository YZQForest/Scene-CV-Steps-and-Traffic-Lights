"""NumPy decoder shared by ONNX and PyTorch; rows = class, score, xmin, ymin, xmax, ymax."""

import cv2
import numpy as np


def nms(det, iou=0.4):
    if not len(det):
        return np.zeros((0, 6), np.float32)
    det = np.asarray(det, dtype=np.float32)
    remaining = np.argsort(-det[:, 1], kind="stable")
    keep = []
    while len(remaining):
        k = remaining[0]
        keep.append(k)
        rest = remaining[1:]
        a = det[k, 2:]
        b = det[rest, 2:]
        inter = np.maximum(
            0, np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])
        ).prod(1)
        union = np.prod(a[2:] - a[:2]) + np.prod(b[:, 2:] - b[:, :2], 1) - inter
        remaining = rest[(det[k, 0] != det[rest, 0]) | (inter / (union + 1e-8) <= iou)]
    return det[keep]


def decode(heat, reg, threshold=0.05, limit=60, trace=None):
    scores = 1 / (1 + np.exp(-np.clip(heat, -40, 40)))
    peaks = np.stack([cv2.dilate(m, np.ones((3, 3), np.uint8)) for m in scores])
    mask = (scores == peaks) & (scores >= threshold)
    if trace is not None:
        trace["above_floor"] = [int(v) for v in (scores >= threshold).sum((1, 2))]
        trace["max_scores"] = scores.max((1, 2)).tolist()
    # Adjacent 3x3 maxima are necessarily equal. Collapse each plateau before top-K.
    for m in mask:
        adj = cv2.filter2D(
            m.astype(np.uint8),
            -1,
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
        )
        tied = (m & (adj > 1)).astype(np.uint8)
        if not tied.any():
            continue
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            tied, connectivity=8
        )
        m[tied > 0] = False
        for k in range(1, count):
            x0, y0, w, h, _ = stats[k]
            yy, xx = np.where(labels[y0 : y0 + h, x0 : x0 + w] == k)
            xx += x0
            yy += y0
            u, v = centroids[k]
            j = ((xx - u) ** 2 + (yy - v) ** 2).argmin()
            m[yy[j], xx[j]] = True
    cls, y, x = np.where(mask)
    if not len(cls):
        if trace is not None:
            trace.update(peaks=[], pre_nms=[])
        return np.zeros((0, 6), np.float32)
    conf = scores[cls, y, x]
    ids = np.argsort(-conf, kind="stable")
    if trace is None:
        ids = ids[:limit]
    cls, x, y, conf = cls[ids], x[ids], y[ids], conf[ids]
    raw = reg[:, y, x]
    xy = (np.stack([x, y]) + 1 / (1 + np.exp(-np.clip(raw[:2], -30, 30)))) * 4
    half = np.exp(np.clip(raw[2:], -4, 6)) * 2
    corners = np.vstack((xy - half, xy + half)).T
    corners = np.clip(corners, 0, scores.shape[-1] * 4)
    arr = np.column_stack((cls, conf, corners)).astype(np.float32)
    if trace is not None:
        trace.update(peaks=arr.tolist(), pre_nms=arr[:limit].tolist())
    return nms(arr[:limit])


def observations(det):
    """No target association. Preserve raw detections and abstain on inconsistent states."""
    rejected = set()
    for i, a in enumerate(det):
        for j in range(i + 1, len(det)):
            b = det[j]
            if {int(a[0]), int(b[0])} not in ({0, 1}, {2, 3}):
                continue
            inter = np.maximum(
                0, np.minimum(a[4:], b[4:]) - np.maximum(a[2:4], b[2:4])
            ).prod()
            union = (a[4:] - a[2:4]).prod() + (b[4:] - b[2:4]).prod() - inter
            if union > 0 and inter >= 0.3 * union:
                rejected.update((i, j))
    lights = [i for i, d in enumerate(det) if d[0] >= 2]
    mixed = len({int(det[i, 0]) for i in lights}) > 1
    if mixed:
        rejected.update(lights)
    return dict(
        conflict=bool(rejected),
        conflicting_indices=sorted(rejected),
        signal_candidate=int(det[lights[0], 0]) if len(lights) == 1 else None,
        signal_status="unassociated_candidate" if len(lights) == 1 else "unknown",
        crossing_authorized=False,
    )
