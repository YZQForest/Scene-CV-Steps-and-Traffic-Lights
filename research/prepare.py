"""Materialize a frozen sample list from user-supplied archives and public SANPO frames."""

import argparse
import hashlib
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from weak_labels import SANPO_BASE_URL, classify_sanpo_mask

DATA = Path(__file__).resolve().parents[1] / "data"


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(url, path):
    if path.is_file():
        return path.read_bytes()
    path.parent.mkdir(exist_ok=True, parents=True)
    for retry in range(4):
        try:
            with urlopen(url, timeout=45) as stream:
                raw = stream.read(32 * 1024 * 1024)
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid PNG: " + url)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(path)
            return raw
        except (OSError, ValueError):
            if retry == 3:
                raise
            time.sleep(2**retry)


def decode(raw):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image")
    return img


def save(path, img, q):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, q]):
        raise IOError(path)


def collect_sanpo(r, cache, verify_masks):
    sid = r["session"]
    cam = r["camera"]
    if not re.fullmatch("[a-zA-Z0-9_-]+", sid) or cam not in (
        "camera_chest",
        "camera_head",
    ):
        raise ValueError("Invalid SANPO key")
    frame = "%06d.png" % int(r["frame"])
    part = sid + "/" + cam + "/left/"

    def load(kind):
        key = part + kind + "/" + frame
        return fetch(SANPO_BASE_URL + "/sanpo-real/" + key, cache / key)

    b = load("video_frames")
    if digest(b) != r["sha256"]:
        raise ValueError("SANPO source hash: " + part + frame)
    if verify_masks:
        cls, _ = classify_sanpo_mask(decode(load("segmentation_masks")))
        if cls != r["terrain"]:
            raise ValueError("SANPO proxy changed: " + part + frame)
    return decode(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archives", type=Path, default=Path("downloads"))
    ap.add_argument("--out", type=Path, default=Path("workspace"))
    ap.add_argument("--verify-masks", action="store_true")
    ap.add_argument(
        "--evaluation-only",
        action="store_true",
        help="Skip training images and stage A",
    )
    args = ap.parse_args()
    cv2.setNumThreads(1)
    src = rows(DATA / "sources.jsonl")
    choose = rows(DATA / "selection.jsonl")
    if len(src) != 1269 or len(choose) != 1106:
        raise ValueError("Index count")
    root = args.out
    if root.exists():
        raise FileExistsError("Choose a new output directory")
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
        if not args.evaluation_only or entry["split"] != "train":
            fused.append((entry, r))
    root.mkdir(parents=True)
    with (
        zipfile.ZipFile(args.archives / "stair.zip") as stairs,
        zipfile.ZipFile(args.archives / "yes.zip") as signals,
    ):
        for r, entry in zip(src, items):
            if args.evaluation_only and r["split"] == "train":
                continue
            lamp = r["group"].startswith("signals/")
            archive = signals if lamp else stairs
            info = archive.getinfo(r["asset"])
            if info.file_size > 32 * 1024 * 1024:
                raise ValueError("Member size")
            raw = archive.read(info)
            if digest(raw) != r["sha256"]:
                raise ValueError("Source mismatch: " + r["asset"])
            im = decode(raw)
            x, y, w, h = r["crop"]
            crop = im[y : y + h, x : x + w]
            if crop.shape[:2] != (h, w):
                raise ValueError("Bad crop")
            save(root / entry["image"], crop, 97)
            if lamp and entry["split"] != "train":
                save(root / "frames" / (r["sha256"] + ".jpg"), im, 95)
    for entry, r in fused:
        if "session" in r:
            save(
                root / entry["image"],
                collect_sanpo(r, args.archives / "sanpo", args.verify_masks),
                95,
            )

    def emit(n, records):
        with (root / n).open("x", encoding="utf8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if not args.evaluation_only:
        emit("manifest.jsonl", items)
    emit("manifest_fused.jsonl", [v for v, _ in fused])
    print("Stage B records", len(fused), "directory", root)


if __name__ == "__main__":
    main()
