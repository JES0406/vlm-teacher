"""Phase 2 — linear probe (d -> 100) on the cached features of the last Layer Pair.

1. Hold out val_size train images (val_size/100 per class, fixed seed); grid-search lr x wd.
2. Retrain on all 50k train images with the best (lr, wd).
3. Score test (top-1/top-5), and write logits for every split x view to cache/<id>/.

The features are standardised with train statistics while training; the saved probe has the
standardisation folded into W and b, so `logits = feats @ W.T + b` on the raw cached features.

    python -m src.probe --config configs/A.yaml
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import ROOT, VIEWS, git_commit, parse_args, seed_everything, write_json

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def topk_acc(logits: torch.Tensor, y: torch.Tensor, ks=(1, 5)) -> dict[str, float]:
    top = logits.topk(max(ks), dim=1).indices
    hit = top == y[:, None]
    return {f"top{k}": hit[:, :k].any(1).float().mean().item() * 100 for k in ks}


def train_probe(x: torch.Tensor, y: torch.Tensor, n_classes: int, lr: float, wd: float,
                epochs: int, batch_size: int, seed: int) -> torch.nn.Linear:
    """AdamW + cosine schedule, cross-entropy. x is already standardised, on DEV."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)
    lin = torch.nn.Linear(x.shape[1], n_classes).to(DEV)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(x) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.05, anneal_strategy="cos")
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g).to(DEV)
        for i in range(0, len(x), batch_size):
            idx = perm[i: i + batch_size]
            loss = F.cross_entropy(lin(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return lin.eval()


def stratified_holdout(labels: np.ndarray, n_val: int, seed: int) -> np.ndarray:
    """Boolean mask of n_val train indices, the same number per class."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per = n_val // len(classes)
    val = np.zeros(len(labels), bool)
    for c in classes:
        val[rng.choice(np.flatnonzero(labels == c), per, replace=False)] = True
    return val


class Standardizer:
    def __init__(self, x: torch.Tensor):
        self.mean = x.mean(0)
        self.std = x.std(0).clamp_min(1e-6)

    def __call__(self, x):
        return (x - self.mean) / self.std

    def fold(self, lin: torch.nn.Linear) -> dict[str, torch.Tensor]:
        """W' x + b' == W ((x - mu) / sd) + b."""
        w = lin.weight.detach() / self.std
        b = lin.bias.detach() - w @ self.mean
        return {"weight": w.float().cpu(), "bias": b.float().cpu()}


def load_feats(cache: Path, name: str, split: str, view: str) -> torch.Tensor:
    return torch.from_numpy(np.load(cache / f"{name}_{split}_{view}.npy")).float().to(DEV)


def main():
    args, cfg = parse_args(__doc__, lambda p: p.add_argument(
        "--seed", type=int, default=None,
        help="repeat with another seed: writes only results/probe_seeds/<id>[_<tag>]_seed<n>.json"))
    pc = cfg["probe"]
    repeat = args.seed is not None and args.seed != cfg["seed"]
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed_everything(cfg["seed"])
    cache = Path(cfg["paths"]["cache"])
    feat = cfg["layers"][-1]["name"]  # last Layer Pair = probe input
    n_classes = cfg.get("num_classes", 100)

    y_tr = torch.from_numpy(np.load(cache / "labels_train.npy")).to(DEV)
    y_te = torch.from_numpy(np.load(cache / "labels_test.npy")).to(DEV)
    x_tr = {v: load_feats(cache, feat, "train", v) for v in VIEWS}
    x_te = {v: load_feats(cache, feat, "test", v) for v in VIEWS}

    # ---- 1. grid search on a held-out part of train
    val = torch.from_numpy(stratified_holdout(y_tr.cpu().numpy(), pc["val_size"], cfg["seed"])).to(DEV)
    fit_x = torch.cat([x_tr[v][~val] for v in pc["train_views"]])
    fit_y = y_tr[~val].repeat(len(pc["train_views"]))
    st = Standardizer(fit_x)
    grid = []
    for lr, wd in itertools.product(pc["lrs"], pc["wds"]):
        lin = train_probe(st(fit_x), fit_y, n_classes, lr, wd, pc["epochs"], pc["batch_size"],
                          cfg["seed"])
        with torch.no_grad():
            acc = topk_acc(lin(st(x_tr["orig"][val])), y_tr[val])
        grid.append({"lr": lr, "wd": wd, **{f"val_{k}": v for k, v in acc.items()}})
        print(f"lr={lr:g} wd={wd:g} val top1={acc['top1']:.2f} top5={acc['top5']:.2f}")
    best = max(grid, key=lambda r: r["val_top1"])
    print("best:", best)

    # ---- 2. retrain on all of train
    all_x = torch.cat([x_tr[v] for v in pc["train_views"]])
    all_y = y_tr.repeat(len(pc["train_views"]))
    st = Standardizer(all_x)
    lin = train_probe(st(all_x), all_y, n_classes, best["lr"], best["wd"], pc["epochs"],
                      pc["batch_size"], cfg["seed"])
    folded = st.fold(lin)

    # ---- 3. logits for every split x view, with the folded probe on raw features
    results = {}
    W, b = folded["weight"].to(DEV), folded["bias"].to(DEV)
    with torch.no_grad():
        for split, xs, ys in (("train", x_tr, y_tr), ("test", x_te, y_te)):
            for v in VIEWS:
                logits = xs[v] @ W.T + b
                if not repeat:
                    np.save(cache / f"logits_{split}_{v}.npy",
                            logits.cpu().numpy().astype(np.float32))
                results[f"{split}_{v}"] = topk_acc(logits, ys)
            avg = (xs["orig"] @ W.T + b).softmax(1) + (xs["flip"] @ W.T + b).softmax(1)
            results[f"{split}_tta"] = topk_acc(avg, ys)
    for k, v in results.items():
        print(f"{k:12s} top1={v['top1']:.2f} top5={v['top5']:.2f}")
    if repeat:
        run_id = cfg["id"] + (f"_{args.tag}" if args.tag else "")
        write_json(ROOT / "results" / "probe_seeds" / f"{run_id}_seed{cfg['seed']}.json", {
            "feature": feat, "grid": grid, "best": {"lr": best["lr"], "wd": best["wd"]},
            "accuracy": results, "seed": cfg["seed"], "commit": git_commit()})
        return

    torch.save({**folded, "feature": feat, "in_features": W.shape[1], "num_classes": n_classes},
               cache / "probe.pt")
    write_json(cache / "probe_metrics.json", {
        "feature": feat, "grid": grid, "best": {"lr": best["lr"], "wd": best["wd"]},
        "accuracy": results, "seed": cfg["seed"], "probe_cfg": pc, "commit": git_commit()})


if __name__ == "__main__":
    main()
