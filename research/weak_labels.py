"""Derive proxy labels from public SANPO masks. No direct height measurement."""

import numpy as np

TERRAIN_UNKNOWN = 0
TERRAIN_FLAT = 1
TERRAIN_STAIRS_UP = 2
TERRAIN_STAIRS_DOWN = 3
TERRAIN_CURB_UP = 4
TERRAIN_CURB_DOWN = 5

TERRAIN_NAMES = {
    TERRAIN_UNKNOWN: "unknown",
    TERRAIN_FLAT: "flat",
    TERRAIN_STAIRS_UP: "stairs_up",
    TERRAIN_STAIRS_DOWN: "stairs_down",
    TERRAIN_CURB_UP: "curb_up",
    TERRAIN_CURB_DOWN: "curb_down",
}

SANPO_BASE_URL = "https://storage.googleapis.com/gresearch/sanpo_dataset/v0"
SANPO_ROAD_IDS = (1, 5)  # road, crosswalk（低处车行道面）
SANPO_SIDEWALK_IDS = (3, 6, 17)  # sidewalk, paved trail, other walkable（高处人行道面）
SANPO_WALKABLE_FLAT_IDS = (3, 5, 6, 17)  # 可通行平坦地面
SANPO_HAZARD_ZERO_IDS = (15, 16, 19)  # stairs, water body, railway track
SANPO_CURB_ID = 2
SANPO_OBSTACLE_ID = 20
SANPO_INACCESSIBLE_ID = 18
SANPO_CROSSWALK_ID = 5


def classify_sanpo_mask(mask_bgr: np.ndarray):
    """基于 SANPO 人工精标语义掩码（R 通道 = semantic_id）严苛分类平地 / 上路沿 / 下路沿。

    返回 (terrain_id, meta_dict)，若不符合任一高纯度几何条件返回 (None, {})。
    """
    sem = mask_bgr[:, :, 2]
    h, w = sem.shape
    lower = sem[int(h * 0.38) :, :]
    if lower.size == 0:
        return None, {}

    # 绝不混入含楼梯、水体或铁轨的画面
    if np.isin(lower, SANPO_HAZARD_ZERO_IDS).any():
        return None, {}

    # 1. 首先检验是否满足“前方横向路沿（上路沿 4 / 下路沿 5）”物理几何法则
    y0_roi, y1_roi = int(h * 0.42), int(h * 0.96)
    x0_roi, x1_roi = int(w * 0.14), int(w * 0.86)
    curb_roi = sem[y0_roi:y1_roi, x0_roi:x1_roi] == SANPO_CURB_ID
    curb_pixels = int(curb_roi.sum())
    roi_area = float(curb_roi.size)

    if curb_pixels > 0 and 0.0025 <= (curb_pixels / roi_area) <= 0.28:
        # 逐列查找存在路沿的列（每列步长 4 提速且不损精度）
        xs_abs = []
        y_mids = []
        below_vals = []
        above_vals = []
        band_h = max(24, int(h * 0.09))
        gap = max(4, int(h * 0.01))

        for rel_x in range(0, x1_roi - x0_roi, 4):
            ys = np.flatnonzero(curb_roi[:, rel_x])
            if ys.size == 0:
                continue
            yt = int(ys[0]) + y0_roi
            yb = int(ys[-1]) + y0_roi
            # 若单列路沿垂直拉伸超过画面 35%，大概率是纵向平行路沿，跳过该列
            if (yb - yt) > int(h * 0.35):
                continue
            abs_x = rel_x + x0_roi
            xs_abs.append(abs_x)
            y_mids.append(0.5 * (yt + yb))

            b_start = min(h, yb + gap)
            b_end = min(h, yb + gap + band_h)
            a_end = max(0, yt - gap)
            a_start = max(0, yt - gap - band_h)
            if b_end - b_start >= 8 and a_end - a_start >= 8:
                below_vals.append(sem[b_start:b_end, abs_x])
                above_vals.append(sem[a_start:a_end, abs_x])

        min_cols = max(12, int((x1_roi - x0_roi) * 0.24 / 4))
        if len(xs_abs) >= min_cols and below_vals and above_vals:
            xs_arr = np.asarray(xs_abs, dtype=np.float32)
            ym_arr = np.asarray(y_mids, dtype=np.float32)
            span_x = float(xs_arr.max() - xs_arr.min()) / float(w)
            cx = float(xs_arr.mean()) / float(w)

            # 显式最小二乘拟合路沿横向斜率 |dy/dx| <= 0.58（兼容 NumPy 2.x），严格剔除路侧平行路沿
            x_span_px = float(xs_arr.max() - xs_arr.min())
            if x_span_px > 10.0:
                xm = xs_arr - xs_arr.mean()
                ym = ym_arr - ym_arr.mean()
                denom = float((xm * xm).sum())
                slope = float(abs((xm * ym).sum()) / denom) if denom > 1e-6 else 9.9
            else:
                slope = 9.9
            if span_x >= 0.20 and 0.18 <= cx <= 0.82 and slope <= 0.58:
                b_cat = np.concatenate(below_vals)
                a_cat = np.concatenate(above_vals)
                b_sw = float(np.isin(b_cat, SANPO_SIDEWALK_IDS).mean())
                b_rd = float(np.isin(b_cat, SANPO_ROAD_IDS).mean())
                a_sw = float(np.isin(a_cat, SANPO_SIDEWALK_IDS).mean())
                a_rd = float(np.isin(a_cat, SANPO_ROAD_IDS).mean())

                # 下路沿(5)：脚前近处是高处人行道，路沿前方远处是低处马路/斑马线
                if b_sw >= 0.52 and a_rd >= 0.42 and b_rd <= 0.16 and a_sw <= 0.22:
                    return TERRAIN_CURB_DOWN, {
                        "slope": round(slope, 3),
                        "span_x": round(span_x, 3),
                        "below_sw": round(b_sw, 3),
                        "above_rd": round(a_rd, 3),
                    }
                # 上路沿(4)：脚前近处是低处马路/斑马线，路沿前方远处是高处人行道
                if b_rd >= 0.45 and a_sw >= 0.52 and b_sw <= 0.16 and a_rd <= 0.22:
                    return TERRAIN_CURB_UP, {
                        "slope": round(slope, 3),
                        "span_x": round(span_x, 3),
                        "below_rd": round(b_rd, 3),
                        "above_sw": round(a_sw, 3),
                    }

    # 2. 否则检验是否满足高纯度平地（1 flat）
    corridor = sem[int(h * 0.55) : int(h * 0.98), int(w * 0.20) : int(w * 0.80)]
    if corridor.size == 0:
        return None, {}
    if (corridor == SANPO_CURB_ID).any() or float(
        (lower == SANPO_CURB_ID).mean()
    ) > 0.002:
        return None, {}

    flat_ratio = float(np.isin(corridor, SANPO_WALKABLE_FLAT_IDS).mean())
    obs_ratio = float((corridor == SANPO_OBSTACLE_ID).mean())
    inacc_ratio = float((corridor == SANPO_INACCESSIBLE_ID).mean())
    road_ratio = float((corridor == 1).mean())
    crosswalk_ratio = float((corridor == SANPO_CROSSWALK_ID).mean())
    if (
        flat_ratio >= 0.75
        and obs_ratio <= 0.015
        and inacc_ratio <= 0.015
        and road_ratio <= 0.10
    ):
        return TERRAIN_FLAT, {
            "flat_ratio": round(flat_ratio, 4),
            "has_crosswalk": crosswalk_ratio >= 0.08,
        }

    return None, {}
