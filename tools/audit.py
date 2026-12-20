"""Recompute published metrics from saved scores. Standard library only, no model."""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
from cohort import public_index  # noqa: E402


def rows(name):
    return [
        json.loads(line)
        for line in (ROOT / name).read_text(encoding="utf8").splitlines()
    ]


def file(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def require(test, msg):
    if not test:
        raise ValueError(msg)


def rank(e):
    p = e["per_class"]
    return (
        e["epoch"] >= 4 and p["flat"]["acc"] >= 0.55,
        e["stair_misclassified_flat"] == 0,
        e["lamp_hazard_after"] <= 14,
        round(e["macro_score"] + 0.03 * p["curb_down"]["correct"], 5),
        -e["flat_false_hazard"],
        -e["lamp_hazard_after"],
    )


def auc(a, k):
    pos = [v["scores"][k - 1] for v in a if v["truth"] == k]
    neg = [v["scores"][k - 1] for v in a if v["truth"] != k]
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (
        len(pos) * len(neg)
    )


def audit_stairs(split, predictions, readouts):
    """Compare readouts on exactly the same stairs, including abstentions."""
    stairs = {v["row"]: v for v in predictions if v["truth"] in (2, 3)}
    for name in ("raw", "adjusted", "fused"):
        counts = Counter()
        for i, v in stairs.items():
            decision = v["pred"] if name == "fused" else readouts[i][name]
            require(decision in (0, 2, 3), "unexpected stair observation")
            counts[v["truth"], decision] += 1
        table = (
            counts[2, 2],
            counts[3, 3],
            counts[2, 3],
            counts[3, 2],
            counts[2, 0] + counts[3, 0],
        )
        print(
            split,
            name,
            "stairs: up %d, down %d, up as down %d, down as up %d, unknown %d" % table,
        )
    for i, v in sorted(stairs.items()):
        raw, adj = readouts[i]["raw"], readouts[i]["adjusted"]
        if raw != adj or adj != v["pred"]:
            print(f"  row {i}, truth {v['truth']}: {raw} -> {adj} -> {v['pred']}")


def audit_readme(summary, total, accepted, correct):
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    for path in ("docs/scene-cv.pdf", "assets/repository-tree.svg"):
        require(f"]({path})" in readme and (ROOT / path).is_file(), path)
    table = {}
    for line in readme.splitlines():
        if line.startswith("|"):
            cells = [cell.strip() for cell in line.split("|")]
            if len(cells) >= 4:
                table[cells[1]] = cells[2].replace(" ", "")

    def ratio(a, b):
        return f"{a}/{b}={100 * a / b:.2f}%"

    def pair(classes, first, second):
        return "·".join(f"{v['correct']}/{v['n']}" for v in (classes[first], classes[second]))

    terrain = summary["terrain_per_class"]
    lights = summary["signal_full_720p"]["by_truth"]
    expected = {
        "地形全样本正确率": ratio(correct, total),
        "地形作答覆盖率": ratio(accepted, total),
        "地形已作答正确率": ratio(correct, accepted),
        "上楼 / 下楼正确数": pair(terrain, "stairs_up", "stairs_down"),
        "上路缘 / 下路缘正确数": pair(terrain, "curb_up", "curb_down"),
        "原图红灯 / 绿灯召回": pair(lights, "red", "green"),
    }
    for label, value in expected.items():
        require(table.get(label) == value, f"README {label}: expected {value}")
    print("README results and document links OK")


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, p = line.split("  ", 1)
        require(sha256((ROOT / p).read_bytes()).hexdigest() == h, p)
    cfg = file("results/recipe.json")
    bench = file("results/benchmark.json")
    require(
        bench["onnx_sha256"]
        == sha256((ROOT / "models/stepsignal-v5.1.onnx").read_bytes()).hexdigest(),
        "ONNX identity",
    )
    base, sel, stage_a, stage_b = public_index()
    require(len({r["asset"] for r in base}) == 1269, "duplicate archive member")
    require(
        Counter(r["split"] for r in stage_a) == {"train": 880, "val": 212, "test": 177},
        "stage A counts",
    )
    for x in base:
        x0, y0, w, h = x["crop"]
        require(min(x0, y0) >= 0 and min(w, h) > 0, "crop bounds")
        stairs = x["group"].startswith("stairs/")
        require(stairs or x["group"].startswith("signals/"), "source group")
        require(not stairs or len(x["boxes"]) > 0, "missing stair annotation")
        for cls, a, b, c, d in x["boxes"]:
            require(
                cls in ((0, 1) if stairs else (2, 3))
                and 0 <= a < c <= w
                and 0 <= b < d <= h,
                "invalid box or class",
            )
    require(len({r["image"] for r in stage_b}) == 1106, "duplicate stage B path")
    require(
        {x["source_row"] for x in sel if "source_row" in x}
        == {
            i
            for i, x in enumerate(base)
            if x["group"].startswith("stairs/") or x["split"] != "train"
        },
        "selection must contain every stair row and only evaluation signal windows",
    )
    print("Index OK: stage A 880/212/177, stage B 572/278/256 (train/val/test)")
    groups = {}
    hashes = {}
    for row in base:
        for field, table in (("group", groups), ("sha256", hashes)):
            require(
                table.setdefault(row[field], row["split"]) == row["split"],
                "stage A split leakage",
            )
    terrain = {}
    for i, x in enumerate(sel):
        if "source_row" in x:
            x = base[x["source_row"]]
            tid = int(x["boxes"][0][0]) + 2 if x["group"].startswith("stairs/") else 0
        else:
            tid = x["terrain"]
        split = x["split"]
        group = x.get("group", x.get("session"))
        require(
            groups.setdefault(group, split) == split
            and hashes.setdefault(x["sha256"], split) == split,
            "split leakage",
        )
        entry = stage_b[i]
        require(
            (entry["split"], entry["terrain"], entry["source_sha256"])
            == (split, tid, x["sha256"]),
            "stage B row alignment",
        )
        terrain[i] = (split, tid)
    require(len(base) == 1269 and len(sel) == 1106, "dataset size")
    require(
        Counter(terrain.values())
        == Counter(
            {
                (s, k): n
                for s, counts in [
                    ("train", [0, 200, 173, 98, 47, 54]),
                    ("val", [161, 48, 38, 13, 12, 6]),
                    ("test", [125, 50, 37, 15, 14, 15]),
                ]
                for k, n in enumerate(counts)
                if n
            }
        ),
        "cohort",
    )
    history = rows("results/history.jsonl")
    require([e["epoch"] for e in history] == list(range(1, 29)), "history order")
    for entry in history:
        classes = list(entry["per_class"].values())
        macro = mean(
            (v["correct"] - 2 * v["reversed_dir"] - 1.8 * v["other_wrong"]) / v["n"]
            for v in classes
        )
        require(abs(macro - entry["macro_score"]) <= 0.0000051, "macro score")
        for v in classes:
            require(
                sum(v[k] for k in ("correct", "reversed_dir", "other_wrong", "unknown"))
                == v["n"],
                "class counts",
            )
    winner = max(history, key=rank)
    require(winner["epoch"] == 28, "selection")
    print(
        "Selected epoch",
        winner["epoch"],
        "eligible under maturity preference",
        sum(rank(e)[0] for e in history),
    )
    limits = [
        cfg["thresholds"][name]
        for name in ("flat", "stairs_up", "stairs_down", "curb_up", "curb_down")
    ]
    records = rows("results/stair_readouts.jsonl")
    readouts = {v["row"]: v for v in records}
    expected = {
        i
        for i, (split, tid) in terrain.items()
        if split in ("val", "test") and tid in (2, 3)
    }
    require(
        len(records) == len(readouts) == 103 and set(readouts) == expected,
        "stair readout IDs",
    )
    for split in ("val", "test"):
        pred = rows("results/" + split + ".jsonl")
        ids = {i for i, (s, t) in terrain.items() if s == split and t}
        require(len(pred) == len(ids) and {v["row"] for v in pred} == ids, "sample IDs")
        forced = 0
        rejected_wrong = below_threshold = 0
        for v in pred:
            require(terrain[v["row"]] == (split, v["truth"]), "truth")
            a = v["scores"]
            hi, second = sorted(a, reverse=True)[:2]
            k = a.index(hi)
            forced += k + 1 == v["truth"]
            if v["pred"] == 0:
                rejected_wrong += k + 1 != v["truth"]
                below_threshold += hi < limits[k]
            require(
                v["pred"]
                == (k + 1 if hi >= limits[k] and hi - second >= cfg["margin"] else 0),
                "thresholds",
            )
        correct = sum(v["truth"] == v["pred"] for v in pred)
        decided = sum(bool(v["pred"]) for v in pred)
        macro = mean(auc(pred, t) for t in range(1, 6))
        print(
            split,
            "saved scores: macro AUC %.6f, argmax %d/%d, accepted %d, correct %d"
            % (macro, forced, len(pred), decided, correct),
        )
        rejected = len(pred) - decided
        print(
            split,
            "saved-score abstentions: %d below threshold, %d margin only, rejected argmax %d wrong / %d correct"
            % (
                below_threshold,
                rejected - below_threshold,
                rejected_wrong,
                rejected - rejected_wrong,
            ),
        )
        audit_stairs(split, pred, readouts)
        summary = bench["splits"][split]
        signals = [r for r in stage_b if r["split"] == split and r["has_signal"]]
        unique = {}
        for r in signals:
            unique.setdefault(r["full_image"], r)
        for kind in ("signal_crop_720p", "signal_full_720p"):
            lights = summary[kind]
            truth = lights["by_truth"]
            selected = signals if kind == "signal_crop_720p" else unique.values()
            counts = Counter(
                ("none", "red", "green", "uncertain")[r["signal_truth"]]
                for r in selected
            )
            require(
                counts == {label: rec["n"] for label, rec in truth.items()},
                "signal label or dedup mismatch",
            )
            require(
                sum(row["n"] for row in truth.values()) == lights["n"], "signal total"
            )
            for color, row in truth.items():
                require(
                    sum(row["pred_dist"].values()) == row["n"]
                    and row["pred_dist"].get(color, 0) == row["correct"],
                    "signal counts",
                )
            for label in ("red", "none"):
                require(
                    lights["false_green_on_" + label]
                    == truth[label]["pred_dist"].get("green", 0),
                    "false green",
                )
        full = summary["signal_full_720p"]
        print(
            split,
            "signal windows",
            len(signals),
            "unique frames",
            len(unique),
            "green on red/empty",
            full["false_green_on_red"],
            full["false_green_on_none"],
        )
        c = summary["terrain_confusion"]
        labels = ("flat", "stairs_up", "stairs_down", "curb_up", "curb_down")
        require(set(c) == set(labels), "class coverage")
        for number, name in enumerate(labels, 1):
            row = c[name]
            cls = summary["terrain_per_class"][name]
            require(
                sum(terrain[i][1] == number for i in ids) == cls["n"]
                and cls["correct"] == row.get(name, 0)
                and cls["unknown"] == row.get("unknown", 0),
                "terrain labels",
            )
            require(
                sum(row.values()) == summary["terrain_per_class"][name]["n"],
                "terrain counts",
            )
        n = sum(sum(v.values()) for v in c.values())
        ok = sum(v.get(k, 0) for k, v in c.items())
        accepted = n - sum(v.get("unknown", 0) for v in c.values())
        print(
            split,
            "ONNX matrix: correct %d/%d, when decided %d/%d" % (ok, n, ok, accepted),
        )
        require(n == len(ids) == summary["terrain_total"], "ONNX cohort")
        print(
            split,
            "ONNX coverage %.2f%%, accuracy %.2f%%, conditional accuracy %.2f%%"
            % (100 * accepted / n, 100 * ok / n, 100 * ok / accepted),
        )
        if split == "test":
            audit_readme(summary, n, accepted, ok)
            require(
                (forced, correct, decided, ok, accepted) == (87, 77, 97, 77, 95)
                and round(macro, 4) == 0.8657,
                "reference mismatch",
            )


if __name__ == "__main__":
    main()
