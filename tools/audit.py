"""Recompute published metrics from saved scores. Standard library only, no model."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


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
    base = rows("data/sources.jsonl")
    sel = rows("data/selection.jsonl")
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
    for split in ("val", "test"):
        pred = rows("results/" + split + ".jsonl")
        ids = {i for i, (s, t) in terrain.items() if s == split and t}
        require(len(pred) == len(ids) and {v["row"] for v in pred} == ids, "sample IDs")
        forced = 0
        for v in pred:
            require(terrain[v["row"]] == (split, v["truth"]), "truth")
            a = v["scores"]
            hi, second = sorted(a, reverse=True)[:2]
            k = a.index(hi)
            forced += k + 1 == v["truth"]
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
        summary = bench["splits"][split]
        for kind in ("signal_crop_720p", "signal_full_720p"):
            lights = summary[kind]
            truth = lights["by_truth"]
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
        c = summary["terrain_confusion"]
        for name, row in c.items():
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
        require(n == len(ids), "ONNX cohort")
        if split == "test":
            require(
                (forced, correct, decided, ok, accepted) == (87, 77, 97, 77, 95)
                and round(macro, 4) == 0.8657,
                "reference mismatch",
            )


if __name__ == "__main__":
    main()
