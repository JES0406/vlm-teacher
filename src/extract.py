"""Phase 1 — one pass of CIFAR-100 (train/test x orig/flip) through the frozen VLM.

Writes resumable shards to cache/<id>/shards/<split>_<view>/ and, once a split/view is
complete, consolidates them into cache/<id>/<feature>_<split>_<view>.npy (fp16, (N, d),
row i = official CIFAR-100 index i).

    python -m src.extract --config configs/A.yaml [--limit 1000] [--splits train test]
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .common import (SPLITS, VIEWS, FeatureExtractor, git_commit, load_cifar100, load_model,
                     parse_args, seed_everything, to_pil, write_json)


def extract_split(fx: FeatureExtractor, images: np.ndarray, out_dir: Path, view: str,
                  resolution: int, batch_size: int, save_every: int) -> dict[str, np.ndarray]:
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    n = len(images)
    shard_size = batch_size * save_every
    starts = list(range(0, n, shard_size))
    for s in tqdm(starts, desc=out_dir.name, unit="shard"):
        path = shard_dir / f"{s:06d}.npz"
        if path.exists():
            continue  # resume
        e = min(n, s + shard_size)
        parts: dict[str, list[np.ndarray]] = {}
        for b in range(s, e, batch_size):
            batch = [to_pil(images[i], view, resolution) for i in range(b, min(e, b + batch_size))]
            for k, v in fx(batch).items():
                parts.setdefault(k, []).append(v)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **{k: np.concatenate(v) for k, v in parts.items()})
        tmp.rename(path)
    shards = [np.load(shard_dir / f"{s:06d}.npz") for s in starts]
    return {k: np.concatenate([sh[k] for sh in shards]) for k in shards[0].files}


def main():
    args, cfg = parse_args(__doc__, lambda p: (
        p.add_argument("--limit", type=int, default=None, help="first N images only (smoke test)"),
        p.add_argument("--splits", nargs="+", default=list(SPLITS)),
        p.add_argument("--views", nargs="+", default=list(VIEWS))))
    seed_everything(cfg["seed"])
    cache = Path(cfg["paths"]["cache"])
    if args.limit:
        cache = cache.with_name(cache.name + f"_limit{args.limit}")
    model, processor, info = load_model(cfg)
    fx = FeatureExtractor(model, processor, cfg)
    print("layers:", [(s.name, s.module, s.pool) for s in fx.specs])

    stats = {}
    for split in args.splits:
        images, labels = load_cifar100(cfg["paths"]["data"], split)
        if args.limit:
            images, labels = images[: args.limit], labels[: args.limit]
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / f"labels_{split}.npy", labels)
        for view in args.views:
            t0 = time.time()
            feats = extract_split(fx, images, cache / f"{split}_{view}", view, cfg["resolution"],
                                  cfg["batch_size"], cfg["save_every"])
            for k, v in feats.items():
                assert len(v) == len(images), (k, v.shape)
                assert np.isfinite(v.astype(np.float32)).all(), f"non-finite values in {k}"
                np.save(cache / f"{k}_{split}_{view}.npy", v)
            stats[f"{split}_{view}"] = {"n": len(images), "seconds": round(time.time() - t0, 1),
                                        "dims": {k: v.shape[1] for k, v in feats.items()}}
            print(split, view, stats[f"{split}_{view}"])

    write_json(cache / "extract_meta.json", {
        "model": info, "variant": cfg["variant"], "resolution": cfg["resolution"],
        "prompt": cfg.get("prompt"), "prompt_text": getattr(fx, "text", None),
        "layers": [vars(s) for s in fx.layers], "extra_features": [vars(s) for s in fx.extra],
        "stats": stats, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
        "commit": git_commit(), "config": cfg})


if __name__ == "__main__":
    main()
