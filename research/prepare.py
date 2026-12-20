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
from cohort import public_index, verify_workspace
from weak_labels import SANPO_BASE_URL, classify_sanpo_mask


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fetch(url, path, expected=None):
    def valid(raw):
        return raw.startswith(b"\x89PNG\r\n\x1a\n") and (
            expected is None or digest(raw) == expected
        )

    if path.is_file():
        raw = path.read_bytes()
        if valid(raw):
            return raw
    path.parent.mkdir(exist_ok=True, parents=True)
    for retry in range(4):
        try:
            with urlopen(url, timeout=45) as stream:
                raw = stream.read(32 * 1024 * 1024)
            if not valid(raw):
                raise ValueError("Invalid PNG or source hash: " + url)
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
        return fetch(
            SANPO_BASE_URL + "/sanpo-real/" + key,
            cache / key,
            r["sha256"] if kind == "video_frames" else None,
        )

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
    src, choose, items, all_fused = public_index()
    fused = [
        (entry, record)
        for entry, record in zip(all_fused, choose)
        if not args.evaluation_only or entry["split"] != "train"
    ]
    root = args.out
    if root.exists():
        raise FileExistsError("Choose a new output directory")
    for name in ("stair.zip", "yes.zip"):
        path = args.archives / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if not zipfile.is_zipfile(path):
            raise ValueError(
                f"{path} is not a ZIP. Check the dataset version and whether the download returned a login page."
            )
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
            try:
                info = archive.getinfo(r["asset"])
            except KeyError as error:
                raise ValueError(
                    f"{archive.filename}: missing {r['asset']}. Use the original archive paths."
                ) from error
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
    verify_workspace(root, training=not args.evaluation_only)
    print("Stage B records", len(fused), "directory", root)


if __name__ == "__main__":
    main()
