"""Public split reconstruction shared by offline audit, preparation and replay.

No image, network or ML dependencies. Row numbers are zero-based.
"""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def public_index():
    src = rows(DATA / "sources.jsonl")
    choose = rows(DATA / "selection.jsonl")
    if len(src) != 1269 or len(choose) != 1106:
        raise ValueError("Expected 1,269 sources and 1,106 selection rows")
    items = []
    for i, r in enumerate(src):
        if r["split"] not in ("train", "val", "test"):
            raise ValueError("Split")
        items.append(
            dict(
                image=f"{r['split']}/{i:04d}.jpg",
                group=r["group"],
                split=r["split"],
                boxes=r["boxes"],
                source_sha256=r["sha256"],
            )
        )
    fused = []
    groups = {}
    seen = {}
    for i, r in enumerate(choose):
        if "source_row" in r:
            j = r["source_row"]
            if type(j) is not int or not 0 <= j < len(items):
                raise ValueError(f"Invalid source_row at selection row {i}")
            x = items[j]
            lamp = x["group"].startswith("signals/")
            entry = dict(
                x,
                source="yes_signal_regression" if lamp else "mendeley_stairs_v2",
                stair_reference=not lamp,
                has_terrain=not lamp,
                has_signal=lamp,
                terrain=0 if lamp else int(x["boxes"][0][0]) + 2,
            )
            if lamp:
                labels = {int(box[0]) for box in x["boxes"]}
                entry.update(
                    full_image=f"frames/{x['source_sha256']}.jpg",
                    signal_truth={
                        frozenset(): 0,
                        frozenset([2]): 1,
                        frozenset([3]): 2,
                    }.get(frozenset(labels), 3),
                )
        else:
            entry = dict(
                image=f"sanpo/{i:04d}.jpg",
                source="google_sanpo_real/" + r["camera"],
                split=r["split"],
                group="sanpo/" + r["session"],
                source_sha256=r["sha256"],
                has_terrain=True,
                has_signal=False,
                terrain=r["terrain"],
                stair_reference=False,
                boxes=[],
            )
        for key, lookup in [("group", groups), ("source_sha256", seen)]:
            if lookup.setdefault(entry[key], entry["split"]) != entry["split"]:
                raise ValueError("Split leakage")
        fused.append(entry)

    return src, choose, items, fused


def verify_workspace(root, *, training=False):
    """Reject partial, reordered or mislabeled splits before processing images."""
    _, _, base, full = public_index()
    selected = rows(root / "manifest_fused.jsonl")
    evaluation = [r for r in full if r["split"] != "train"]
    if selected != full and (training or selected != evaluation):
        raise ValueError(
            "Expected frozen manifest order. Training requires a full workspace without --evaluation-only."
        )
    records = list(selected)
    if training:
        if rows(root / "manifest.jsonl") != base:
            raise ValueError("Unexpected stage A manifest")
        records.extend(base)
    for row in records:
        if training or row["split"] != "train":
            for key in ("image", "full_image"):
                if key in row and not (root / row[key]).is_file():
                    raise FileNotFoundError(root / row[key])
    return selected
