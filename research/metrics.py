import numpy as np
import torch
from post import decode


def ious(box, arr):
    area = lambda x: np.maximum(0, x[..., 2:] - x[..., :2]).prod(-1)
    intersection = np.maximum(
        0, np.minimum(box[2:], arr[:, 2:]) - np.maximum(box[:2], arr[:, :2])
    ).prod(1)
    return intersection / (area(box) + area(arr) - intersection + 1.0e-8)


def report(records, names):
    # Interpolated 101-point precision, IoU thresholds .50:.05:.95. No COCO area filtering.
    result = {}
    for k, name in enumerate(names):
        truth = [g[g[:, 0] == k, 1:] for _, g, _ in records]
        total = sum(map(len, truth))
        if total == 0:
            raise ValueError("No annotations for " + name)
        predictions = sorted(
            [
                (float(d[1]), i, d[2:])
                for i, (_, _, dets) in enumerate(records)
                for d in dets
                if d[0] == k
            ],
            key=lambda a: -a[0],
        )
        aps = []
        for threshold in np.linspace(0.5, 0.95, 10):
            matched = [np.zeros(len(g), bool) for g in truth]
            labels = np.zeros(len(predictions))
            for j, (_, i, box) in enumerate(predictions):
                if not len(truth[i]):
                    continue
                ov = ious(box, truth[i])
                ov[matched[i]] = -1
                m = ov.argmax()
                if ov[m] >= threshold:
                    labels[j] = 1
                    matched[i][m] = True
            tp = np.cumsum(labels)
            prec = tp / np.arange(1, len(tp) + 1)
            recall = tp / total
            envelope = np.maximum.accumulate(prec[::-1])[::-1]
            aps.append(
                float(
                    np.mean(
                        np.append(envelope, 0)[
                            np.searchsorted(recall, np.linspace(0, 1, 101))
                        ]
                    )
                )
            )
            if len(aps) == 1:
                top = sum(score >= 0.5 for score, _, _ in predictions)
                hits = int(labels[:top].sum())
                result[name] = {
                    "n": total,
                    "AP50": aps[0],
                    "recall@0.5": hits / total,
                    "precision@0.5": hits / max(1, top),
                }
        result[name]["AP50-95"] = float(np.mean(aps))
    result["mAP50"] = float(np.mean([result[n]["AP50"] for n in names]))
    result["mAP50-95"] = float(np.mean([result[n]["AP50-95"] for n in names]))
    result.update(risks(records, names))
    return result


def risks(records, names):
    red = "green_anywhere_on_red_frame@score0.5"
    nongreen = "green_on_non_green_frames@score0.5"
    empty = "green_on_empty_crops@score0.5"
    overlap = "green_over_red@score0.5_iou0.3"
    stairs = "green_on_stairs_without_green@score0.5"
    keys = [red, nongreen, empty, overlap, stairs, "up_over_down", "down_over_up"] + [
        "miss_" + n for n in names
    ]
    events = {k: [] for k in keys}
    totals = dict.fromkeys(keys, 0)

    def count(k, eligible, hit):
        if eligible:
            totals[k] += 1
            if hit:
                events[k].append(img)

    for img, g, dets in records:
        pred = dets[dets[:, 1] >= 0.5]
        reds = g[g[:, 0] == 2, 1:]
        downs = g[g[:, 0] == 1, 1:]
        greens = pred[pred[:, 0] == 3, 2:]
        ups = pred[pred[:, 0] == 0, 2:]
        no_green = not np.any(g[:, 0] == 3)
        count(nongreen, no_green, len(greens))
        count(red, no_green and len(reds), len(greens))
        count(stairs, no_green and np.any(g[:, 0] < 2), len(greens))
        count(empty, not len(g), len(greens))
        count(overlap, len(reds), any(np.any(ious(b, reds) >= 0.3) for b in greens))
        upgt = g[g[:, 0] == 0, 1:]
        count(
            "down_over_up",
            len(upgt),
            any(np.any(ious(b, upgt) >= 0.3) for b in pred[pred[:, 0] == 1, 2:]),
        )
        count(
            "up_over_down", len(downs), any(np.any(ious(b, downs) >= 0.3) for b in ups)
        )
        for k, name in enumerate(names):
            truth = g[g[:, 0] == k, 1:]
            if not len(truth):
                continue
            matched = np.zeros(len(truth), bool)
            for d in sorted(pred[pred[:, 0] == k], key=lambda d: -d[1]):
                ov = ious(d[2:], truth)
                ov[matched] = -1
                j = ov.argmax()
                if ov[j] >= 0.5:
                    matched[j] = True
            count("miss_" + name, True, not matched.all())
    return dict(
        **events,
        red_frames=totals[overlap],
        risk_counts={
            key: dict(
                frames=len(images),
                eligible=totals[key],
                rate=len(images) / totals[key] if totals[key] else None,
            )
            for key, images in events.items()
        },
    )


@torch.inference_mode()
def evaluate(net, loader, device, names, save_path=None):
    net.eval()
    records = []
    for images, boxes, ids in loader:
        heat, reg = net(images.to(device))
        for img, g, a, b in zip(
            ids, boxes, heat.float().cpu().numpy(), reg.float().cpu().numpy()
        ):
            records.append((img, g, decode(a, b, 0.01)))
    if save_path is not None:
        import json

        with save_path.open("w", encoding="utf-8") as f:
            for img, gt, pred in records:
                f.write(
                    json.dumps(
                        dict(
                            image=img,
                            ground_truth=gt.tolist(),
                            predictions=pred.tolist(),
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
    return report(records, names)
