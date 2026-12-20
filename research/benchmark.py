"""Reference end-to-end evaluation on the released graph and published splits."""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

TERRAIN_NAMES = {
    0: "unknown",
    1: "flat",
    2: "stairs_up",
    3: "stairs_down",
    4: "curb_up",
    5: "curb_down",
}
SIGNAL_NAMES = {0: "none", 1: "red", 2: "green", 3: "conflict_or_uncertain"}
OPPOSITE_TERRAIN = {2: 3, 3: 2, 4: 5, 5: 4}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to_720p_rgb(bgr: np.ndarray) -> np.ndarray:
    """将任意尺寸 BGR 图像等比补边为 [1, 720, 1280, 3] uint8 RGB。"""
    h, w = bgr.shape[:2]
    scale = min(1280.0 / w, 720.0 / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.full((720, 1280, 3), 114, np.uint8)
    top, left = (720 - nh) // 2, (1280 - nw) // 2
    canvas[top : top + nh, left : left + nw] = cv2.resize(
        bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
    )[:, :, ::-1]
    return canvas[None]


def build_stress_frames(cache_root: Path, rows: list):
    """构造 36 帧确定性开放集非地面/极端压力测试 720p RGB 帧。"""
    rng = np.random.default_rng(2026)
    frames = [
        ("solid_black", np.zeros((1, 720, 1280, 3), dtype=np.uint8)),
        ("solid_white", np.full((1, 720, 1280, 3), 255, dtype=np.uint8)),
        ("solid_gray114", np.full((1, 720, 1280, 3), 114, dtype=np.uint8)),
        (
            "solid_blue_sky",
            np.broadcast_to(
                np.array([135, 190, 235], np.uint8), (1, 720, 1280, 3)
            ).copy(),
        ),
    ]
    for i in range(6):
        frames.append(
            (
                f"random_noise_{i}",
                rng.integers(0, 256, size=(1, 720, 1280, 3), dtype=np.uint8),
            )
        )
    for i in range(6):
        img = np.full((720, 1280, 3), int(rng.integers(10, 60)), dtype=np.uint8)
        for _ in range(3):
            cx, cy = int(rng.integers(100, 1180)), int(rng.integers(80, 520))
            col = tuple(int(c) for c in rng.integers(150, 256, size=3))
            cv2.circle(img, (cx, cy), int(rng.integers(15, 50)), col, -1)
        frames.append((f"color_blob_{i}", img[None]))
    sanpo_test = [
        r
        for r in rows
        if r["split"] == "test"
        and str(r.get("source", "")).startswith("google_sanpo_real")
    ][:20]
    for idx, r in enumerate(sanpo_test):
        pic = cv2.imread(str(cache_root / r["image"]))
        if pic is None:
            continue
        h, w = pic.shape[:2]
        frames.append(
            (
                f"sky_building_crop_{idx}",
                to_720p_rgb(pic[0 : max(64, int(h * 0.30)), :]),
            )
        )
    return frames


def summarize_signal_records(recs: list, truth_key: str):
    """汇总红绿灯逐类识别准确率、反色率、危险误绿率与高差误触发。"""
    by_sig = {}
    for sid in (0, 1, 2):
        sub = [x for x in recs if x[truth_key] == sid]
        if not sub:
            continue
        correct = sum(x["pred_signal"] == sid for x in sub)
        decided = [x for x in sub if x["pred_signal"] != 3]
        dec_ok = sum(x["pred_signal"] == sid for x in decided)
        by_sig[SIGNAL_NAMES[sid]] = {
            "n": len(sub),
            "correct": correct,
            "acc": round(correct / len(sub), 4),
            "acc_when_decided": round(dec_ok / len(decided), 4) if decided else None,
            "pred_dist": {
                SIGNAL_NAMES[k]: v
                for k, v in sorted(Counter(x["pred_signal"] for x in sub).items())
            },
        }
    red_sub = [x for x in recs if x[truth_key] == 1]
    green_sub = [x for x in recs if x[truth_key] == 2]
    none_sub = [x for x in recs if x[truth_key] == 0]
    return {
        "n": len(recs),
        "by_truth": by_sig,
        "false_green_on_red": sum(x["pred_signal"] == 2 for x in red_sub),
        "false_red_on_green": sum(x["pred_signal"] == 1 for x in green_sub),
        "false_green_on_none": sum(x["pred_signal"] == 2 for x in none_sub),
        "terrain_hazard_triggers": sum(x["pred_terrain"] in (2, 3, 4, 5) for x in recs),
        "terrain_flat_triggers": sum(x["pred_terrain"] == 1 for x in recs),
    }


def eval_onnx_model(
    onnx_path: Path,
    cache_root: Path,
    rows: list,
    stress_frames: list,
    splits=("val", "test"),
):
    """端到端 720p ONNX Runtime 全面评测。"""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    active_provider = sess.get_providers()[0]

    in0 = sess.get_inputs()[0]
    outs = [(o.name, o.type, o.shape) for o in sess.get_outputs()]
    contract_ok = (
        in0.name == "image"
        and in0.type == "tensor(uint8)"
        and in0.shape == [1, 720, 1280, 3]
        and outs
        == [("signal", "tensor(int64)", [1]), ("terrain", "tensor(int64)", [1])]
    )
    _ = sess.run(None, {"image": np.zeros((1, 720, 1280, 3), dtype=np.uint8)})

    cpu_sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    cpu_dummy = np.zeros((1, 720, 1280, 3), dtype=np.uint8)
    _ = cpu_sess.run(None, {"image": cpu_dummy})
    cpu_ms = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = cpu_sess.run(None, {"image": cpu_dummy})
        cpu_ms.append((time.perf_counter() - t0) * 1000.0)

    report = {
        "onnx_path": onnx_path.name,
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": sha256_file(onnx_path),
        "contract_ok": contract_ok,
        "ort_provider": active_provider,
        "cpu_2t_ms_mean": round(float(np.mean(cpu_ms)), 2),
        "splits": {},
    }

    for sp in splits:
        sub_rows = [r for r in rows if r["split"] == sp]
        t_records = []
        s_crop_records = []
        s_full_records = []

        for r in sub_rows:
            if not r["has_terrain"]:
                continue
            pic = cv2.imread(str(cache_root / r["image"]))
            if pic is None:
                continue
            sig_out, ter_out = sess.run(None, {"image": to_720p_rgb(pic)})
            t_records.append(
                {
                    "image": r["image"],
                    "source": r["source"],
                    "stair_reference": r.get("stair_reference", False),
                    "truth": int(r["terrain"]),
                    "pred_terrain": int(ter_out[0]),
                    "pred_signal": int(sig_out[0]),
                }
            )

        seen_full = set()
        for r in sub_rows:
            if not r.get("has_signal"):
                continue
            pic = cv2.imread(str(cache_root / r["image"]))
            if pic is not None:
                sig_out, ter_out = sess.run(None, {"image": to_720p_rgb(pic)})
                s_crop_records.append(
                    {
                        "image": r["image"],
                        "truth_signal": int(r.get("signal_truth", 0)),
                        "pred_signal": int(sig_out[0]),
                        "pred_terrain": int(ter_out[0]),
                    }
                )

            full_rel = r.get("full_image")
            if (
                full_rel
                and full_rel not in seen_full
                and (cache_root / full_rel).is_file()
            ):
                seen_full.add(full_rel)
                fpic = cv2.imread(str(cache_root / full_rel))
                if fpic is not None:
                    sig_f, ter_f = sess.run(None, {"image": to_720p_rgb(fpic)})
                    s_full_records.append(
                        {
                            "image": full_rel,
                            "truth_signal": int(r.get("signal_truth", 0)),
                            "pred_signal": int(sig_f[0]),
                            "pred_terrain": int(ter_f[0]),
                        }
                    )

        terrain_metrics = {}
        confusion = {}
        for tid in (1, 2, 3, 4, 5):
            cls_recs = [x for x in t_records if x["truth"] == tid]
            if not cls_recs:
                continue
            name = TERRAIN_NAMES[tid]
            n = len(cls_recs)
            correct = sum(x["pred_terrain"] == tid for x in cls_recs)
            unknown = sum(x["pred_terrain"] == 0 for x in cls_recs)
            opp = OPPOSITE_TERRAIN.get(tid, -1)
            reversed_dir = (
                sum(x["pred_terrain"] == opp for x in cls_recs) if opp > 0 else 0
            )
            other_wrong = n - correct - unknown - reversed_dir
            non_unknown = n - unknown
            terrain_metrics[name] = {
                "n": n,
                "correct": correct,
                "reversed_dir": reversed_dir,
                "other_wrong": other_wrong,
                "unknown": unknown,
                "acc_overall": round(correct / n, 4),
                "acc_when_decided": round(correct / non_unknown, 4)
                if non_unknown
                else None,
                "reverse_rate": round(reversed_dir / n, 4),
                "unknown_rate": round(unknown / n, 4),
            }
            confusion[name] = {
                TERRAIN_NAMES[k]: v
                for k, v in sorted(Counter(x["pred_terrain"] for x in cls_recs).items())
            }

        flat_recs = [x for x in t_records if x["truth"] == 1]
        stair_recs = [x for x in t_records if x["truth"] in (2, 3)]
        report["splits"][sp] = {
            "terrain_total": len(t_records),
            "terrain_per_class": terrain_metrics,
            "terrain_confusion": confusion,
            "flat_n": len(flat_recs),
            "flat_false_hazard": sum(
                x["pred_terrain"] in (2, 3, 4, 5) for x in flat_recs
            )
            if flat_recs
            else None,
            "stair_n": len(stair_recs),
            "stair_misclassified_flat": sum(x["pred_terrain"] == 1 for x in stair_recs)
            if stair_recs
            else None,
            "signal_full_720p": summarize_signal_records(s_full_records, "truth_signal")
            if s_full_records
            else None,
            "signal_crop_720p": summarize_signal_records(s_crop_records, "truth_signal")
            if s_crop_records
            else None,
        }

    stress_res = []
    for tag, arr in stress_frames:
        s_o, t_o = sess.run(None, {"image": arr})
        stress_res.append({"tag": tag, "signal": int(s_o[0]), "terrain": int(t_o[0])})
    report["open_set_stress"] = {
        "n": len(stress_res),
        "terrain_unknown_ok": sum(x["terrain"] == 0 for x in stress_res),
        "terrain_false_hazard": sum(x["terrain"] in (2, 3, 4, 5) for x in stress_res),
        "terrain_false_flat": sum(x["terrain"] == 1 for x in stress_res),
        "signal_false_green": sum(x["signal"] == 2 for x in stress_res),
    }
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "models/stepsignal-v5.1.onnx",
    )
    ap.add_argument("--output", type=Path, default=Path("replay.json"))
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = [
        json.loads(s)
        for s in (args.data / "manifest_fused.jsonl").read_text().splitlines()
    ]
    for split, expected in [("val", (117, 161, 160)), ("test", (131, 125, 125))]:
        sub = [r for r in rows if r["split"] == split]
        if (
            sum(r["has_terrain"] for r in sub),
            sum(r["has_signal"] for r in sub),
            len({r["full_image"] for r in sub if r["has_signal"]}),
        ) != expected:
            raise ValueError("Missing evaluation records")
        for row in sub:
            for key in ("image", "full_image"):
                if key in row and not (args.data / row[key]).is_file():
                    raise FileNotFoundError(row[key])
    results = eval_onnx_model(
        args.model, args.data, rows, build_stress_frames(args.data, rows)
    )
    if not results["contract_ok"]:
        raise RuntimeError("Contract mismatch")
    for split, expected in [("val", (117, 161, 160)), ("test", (131, 125, 125))]:
        t = results["splits"][split]
        if (
            t["terrain_total"],
            t["signal_crop_720p"]["n"],
            t["signal_full_720p"]["n"],
        ) != expected:
            raise ValueError("Incomplete replay")
    with args.output.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2)
    print(args.output)
