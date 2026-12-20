"""Write exports/<id>/ — the self-contained directory TopKD-imat's CachedTeacher reads.

Contract (PRD, phase 2):
  logits_{train,test}_{orig,flip}.npy               float32 (N, 100), row i = CIFAR-100 index i
  features_pair{k}_{train,test}_{orig,flip}.npy     float16 (N, d_k), k = 0..K-1 shallow -> deep;
                                                    the last pair is the probe input
  labels_{train,test}.npy                           int64 (N,)
  probe.pt                                          {"weight": (100, d), "bias": (100,)}
  meta.json                                         checkpoint, resolution, layers, accuracy, commit
Extra features that are not Layer Pairs go to extra/ (not part of the contract).

The same arrays are also laid out (as hard links, no extra disk) the way TopKD-imat's
CachedTeacher reads them (`topkd_imat/teachers/cached.py`, format "topkd-teacher-export" v1):
  manifest.json, {train,test}/{orig,flip}/logits.npy, {train,test}/{orig,flip}/pair_<k>.npy

    python -m src.export --config configs/A.yaml
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from .common import SPLITS, VIEWS, git_commit, load_cifar100, parse_args, write_json

N = {"train": 50_000, "test": 10_000}


def _place(src: Path, dst: Path) -> None:
    """Hard link when possible (same filesystem, no extra disk), else copy."""
    dst.unlink(missing_ok=True)
    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def write_topkd_layout(out: Path, n_pairs: int, n_classes: int, dims: list[int],
                       source: dict) -> None:
    """The layout and manifest of TopKD-imat's CachedTeacher, pointing at the same files."""
    for split in SPLITS:
        for v in VIEWS:
            d = out / split / v
            d.mkdir(parents=True, exist_ok=True)
            _place(out / f"logits_{split}_{v}.npy", d / "logits.npy")
            for k in range(n_pairs):
                _place(out / f"features_pair{k}_{split}_{v}.npy", d / f"pair_{k}.npy")
    write_json(out / "manifest.json", {
        "format": "topkd-teacher-export", "version": 1, "dataset": "CIFAR-100",
        "num_classes": n_classes, "layer_pairs": n_pairs, "dims": dims,
        "splits": {s: {"size": N[s], "views": list(VIEWS)} for s in SPLITS},
        "source": source})


def validate(out: Path, n_pairs: int, n_classes: int, data_dir: str) -> dict:
    """Checks the export against the contract and against the official CIFAR-100 labels."""
    probe = torch.load(out / "probe.pt")
    W, b = probe["weight"].numpy(), probe["bias"].numpy()
    checks = {}
    for split in SPLITS:
        y = np.load(out / f"labels_{split}.npy")
        _, y_official = load_cifar100(data_dir, split)
        assert y.dtype == np.int64 and y.shape == (N[split],)
        assert (y == y_official).all(), f"labels_{split} not in official order"
        for v in VIEWS:
            lg = np.load(out / f"logits_{split}_{v}.npy")
            assert lg.dtype == np.float32 and lg.shape == (N[split], n_classes), lg.shape
            assert np.isfinite(lg).all()
            for k in range(n_pairs):
                f = np.load(out / f"features_pair{k}_{split}_{v}.npy", mmap_mode="r")
                assert f.dtype == np.float16 and f.shape[0] == N[split] and f.ndim == 2, f.shape
            last = np.load(out / f"features_pair{n_pairs - 1}_{split}_{v}.npy").astype(np.float32)
            rec = last @ W.T + b
            assert np.allclose(rec, lg, atol=1e-2 * max(1.0, np.abs(lg).max())), \
                "logits != probe(last pair features)"
            checks[f"{split}_{v}_top1"] = float((lg.argmax(1) == y).mean() * 100)
    return checks


def main():
    args, cfg = parse_args(__doc__)
    cache, out = Path(cfg["paths"]["cache"]), Path(cfg["paths"]["export"])
    out.mkdir(parents=True, exist_ok=True)
    em = json.loads((cache / "extract_meta.json").read_text())
    pm = json.loads((cache / "probe_metrics.json").read_text())
    names = [layer["name"] for layer in em["layers"]]

    for split in SPLITS:
        _place(cache / f"labels_{split}.npy", out / f"labels_{split}.npy")
        for v in VIEWS:
            _place(cache / f"logits_{split}_{v}.npy", out / f"logits_{split}_{v}.npy")
            for k, name in enumerate(names):
                _place(cache / f"{name}_{split}_{v}.npy", out / f"features_pair{k}_{split}_{v}.npy")
            for extra in em["extra_features"]:
                (out / "extra").mkdir(exist_ok=True)
                _place(cache / f"{extra['name']}_{split}_{v}.npy",
                       out / "extra" / f"{extra['name']}_{split}_{v}.npy")
    probe = torch.load(cache / "probe.pt")
    torch.save({"weight": probe["weight"], "bias": probe["bias"]}, out / "probe.pt")

    n_classes = probe["weight"].shape[0]
    checks = validate(out, len(names), n_classes, cfg["paths"]["data"])
    dims = {f"pair{k}": int(np.load(out / f"features_pair{k}_test_orig.npy", mmap_mode="r").shape[1])
            for k in range(len(names))}
    meta = {
        "teacher_id": cfg["id"],
        "variant": cfg["variant"],
        "checkpoint": em["model"]["checkpoint"],
        "checkpoint_snapshot": em["model"]["snapshot"],
        "dtype": em["model"]["dtype"],
        "resolution": em["resolution"],
        "resize": "bicubic from 32x32; flip view = horizontal flip before resizing",
        "prompt": em.get("prompt_text"),
        "num_classes": n_classes,
        "dataset": "CIFAR-100",
        "views": list(VIEWS),
        "layer_pairs": [{"pair": k, **layer, "dim": dims[f"pair{k}"]}
                        for k, layer in enumerate(em["layers"])],
        "extra_features": em["extra_features"],
        "probe": {"input": f"features_pair{len(names) - 1}", "best_hparams": pm["best"],
                  "accuracy": pm["accuracy"]},
        "validation": checks,
        "extract_commit": em["commit"],
        "commit": git_commit(),
    }
    write_json(out / "meta.json", meta)
    write_topkd_layout(out, len(names), n_classes, list(dims.values()), {
        k: meta[k] for k in ("teacher_id", "variant", "checkpoint", "checkpoint_snapshot",
                             "resolution", "prompt", "layer_pairs", "commit")}
        | {"probe_test_top1": pm["accuracy"]["test_orig"]["top1"]})
    print(json.dumps(meta["probe"]["accuracy"], indent=1))
    print("export OK:", out)


if __name__ == "__main__":
    main()
