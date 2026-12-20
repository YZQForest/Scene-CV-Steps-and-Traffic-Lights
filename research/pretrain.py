"""Stage A. Weighted heatmap regression and geometry. Linux CUDA."""

import argparse
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from metrics import evaluate
from model import CLASSES, Detector
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import Scenes, collate, read_manifest


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


def stair_diou(raw, heat, reg, mask):
    pos = (heat[:, :2] == 1).any(1) & (mask[:, 0] > 0)
    # Shared grid origin cancels. Choose positives only; clipping limits exp gradients.
    p = raw.permute(0, 2, 3, 1)[pos]
    q = reg.permute(0, 2, 3, 1)[pos]
    pc = p[:, :2].sigmoid()
    gc = q[:, :2]
    pw = p[:, 2:].clamp(-4, 6).exp()
    gw = q[:, 2:].exp()
    lo1, hi1 = pc - pw / 2, pc + pw / 2
    lo2, hi2 = gc - gw / 2, gc + gw / 2
    inter = (torch.minimum(hi1, hi2) - torch.maximum(lo1, lo2)).clamp_min(0).prod(1)
    union = pw.prod(1) + gw.prod(1) - inter
    diag = (torch.maximum(hi1, hi2) - torch.minimum(lo1, lo2)).square().sum(1)
    return (
        1
        - inter / union.clamp_min(1e-6)
        + (pc - gc).square().sum(1) / diag.clamp_min(1e-6)
    ).sum() / max(1, len(p))


def objective(out, heat, reg, mask, recipe="joint22"):
    logits, raw = [t.float() for t in out]
    target = heat.clamp(0, 1)
    p = logits.sigmoid()
    cls = torch.tensor(
        [2.0, 2.2, 1.0, 1.0], device=logits.device, dtype=logits.dtype
    ).view(1, 4, 1, 1)
    pos_mass = (target * cls).sum().clamp_min(1.0)
    positive = target * (1 - p).square() * F.logsigmoid(logits)
    negative = (1 - target).pow(4) * p.square() * F.logsigmoid(-logits)
    focal = -(cls * positive + negative).sum() / pos_mass
    offset = F.smooth_l1_loss(
        raw[:, :2].sigmoid(), reg[:, :2], reduction="none", beta=0.1
    )
    size = F.smooth_l1_loss(raw[:, 2:], reg[:, 2:], reduction="none", beta=0.2)
    normalizer = (mask.sum() * 4).clamp_min(1.0)
    base_loss = (offset + size).mul(mask).sum() / normalizer
    diou = stair_diou(raw, heat, reg, mask) if recipe == "joint22" else 0.0
    return focal + base_loss + 0.35 * diou


def save_atomic(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--fp32", action="store_true")
    p.add_argument(
        "--recipe", choices=("control", "balanced", "joint22", "cnn"), default="joint22"
    )
    args = p.parse_args()
    if os.sys.platform != "linux":
        raise SystemExit("Linux CUDA required")
    if not torch.cuda.is_available():
        raise SystemExit("This training command requires a CUDA server.")
    if args.size % 32 or args.size < 128 or args.batch < 2:
        raise ValueError("Invalid size/batch")
    if not args.resume and any(
        (args.run / n).exists()
        for n in ("best.pt", "last.pt", "history.jsonl", "config.json")
    ):
        raise FileExistsError("Use --resume or choose a new --run")
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(0)
    rows = read_manifest(args.data)
    import hashlib

    digest = hashlib.sha256((args.data / "manifest.jsonl").read_bytes()).hexdigest()
    ck = None
    if args.resume:
        ck = torch.load(args.run / "last.pt", map_location="cpu", weights_only=True)
        if digest != ck["manifest"]:
            raise ValueError("Data changed since training")
        if args.resume and args.size != ck["size"]:
            raise ValueError("Input size changed")
        args.size = ck["size"]
    recipe = ck["recipe"] if ck is not None else args.recipe
    net = Detector(pretrained=ck is None and not args.scratch, cnn=recipe == "cnn").to(
        device
    )
    if ck is not None:
        net.load_state_dict(ck["model"])

    def validation(split):
        return DataLoader(
            Scenes(args.data, rows, split, args.size),
            batch_size=args.batch,
            worker_init_fn=seed_worker,
            num_workers=args.workers,
            pin_memory=True,
            collate_fn=collate,
        )

    args.run.mkdir(parents=True, exist_ok=True)
    from collections import Counter

    train = Scenes(args.data, rows, "train", args.size)
    labels = [int(r["boxes"][0][0]) if r["boxes"] else -1 for r in train.rows]
    counts = Counter(labels)
    print("Training composition", counts, flush=True)
    weights = [1 / counts[k] ** 0.5 for k in labels]
    if recipe != "control":
        target = {0: 0.25, 1: 0.25, 2: 0.19, 3: 0.19, -1: 0.12}
        freq = Counter((k, r["group"]) for k, r in zip(labels, train.rows))
        weights = [
            1 / min(freq[k, r["group"]], 16) ** 0.5 if k < 2 and k >= 0 else 1.0
            for k, r in zip(labels, train.rows)
        ]
        sums = {k: sum(w for w, y in zip(weights, labels) if y == k) for k in counts}
        weights = [w * target[k] / sums[k] for k, w in zip(labels, weights)]
    sampler = WeightedRandomSampler(weights, len(labels), replacement=True)
    loader = DataLoader(
        train,
        batch_size=args.batch,
        sampler=sampler,
        drop_last=True,
        pin_memory=True,
        worker_init_fn=seed_worker,
        num_workers=args.workers,
    )
    if not len(loader):
        raise ValueError("Batch too large")
    val = validation("val")
    groups = [
        {"params": net.backbone.parameters(), "lr": 2e-4 if not args.scratch else 1e-3},
        {
            "params": [
                v for k, v in net.named_parameters() if not k.startswith("backbone.")
            ],
            "lr": 1e-3,
        },
    ]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=not args.fp32)
    start, best = 0, -1
    if args.resume:
        old = json.loads((args.run / "config.json").read_text())
        for key in (
            "seed",
            "epochs",
            "batch",
            "workers",
            "fp32",
            "scratch",
            "size",
            "recipe",
        ):
            if old[key] != getattr(args, key):
                raise ValueError("Resume configuration mismatch: " + key)
        if args.epochs != ck["epochs"]:
            raise ValueError("Resume with original --epochs")
        opt.load_state_dict(ck["opt"])
        schedule.load_state_dict(ck["schedule"])
        scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        torch.set_rng_state(ck["rng"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        random.setstate(ck["random"])
    else:
        (args.run / "config.json").write_text(
            json.dumps(vars(args), default=str, indent=2)
        )
    for epoch in range(start, args.epochs):
        # Per-epoch sampler and worker base seeds also survive a process restart.
        loader.generator = torch.Generator().manual_seed(args.seed + 2 * epoch)
        sampler.generator = torch.Generator().manual_seed(args.seed + 2 * epoch + 1)
        net.train()
        loss_sum = 0.0
        for batch in loader:
            x, h, r, m = [t.to(device, non_blocking=True) for t in batch]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=not args.fp32):
                out = net(x)
            loss = objective(out, h, r, m, "joint22" if recipe == "cnn" else recipe)
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss diverged, retry --fp32")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach().item()
        schedule.step()
        scores = evaluate(net, val, device, CLASSES)
        log = {"epoch": epoch + 1, "loss": loss_sum / len(loader), **scores}
        with (args.run / "history.jsonl").open("a") as f:
            f.write(json.dumps(log) + "\n")
        print(
            epoch + 1,
            round(log["loss"], 4),
            "mAP50",
            round(scores["mAP50"], 4),
            "green on non-green",
            len(scores["green_on_non_green_frames@score0.5"]),
            "down misses",
            len(scores["miss_stairs_down"]),
            flush=True,
        )
        state = dict(
            recipe=recipe,
            model=net.state_dict(),
            classes=list(CLASSES),
            size=args.size,
            epoch=epoch,
            manifest=digest,
        )
        if scores["mAP50-95"] > best:
            best = scores["mAP50-95"]
            save_atomic(state, args.run / "best.pt")
        save_atomic(
            dict(
                **state,
                epochs=args.epochs,
                opt=opt.state_dict(),
                schedule=schedule.state_dict(),
                scaler=scaler.state_dict(),
                best=best,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
                random=random.getstate(),
            ),
            args.run / "last.pt",
        )


if __name__ == "__main__":
    main()
