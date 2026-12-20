"""Phase 0 — memory and throughput check of one candidate checkpoint.

Loads the model once and, for each variant config (A: encoder, B: full model):
  * runs `--n` CIFAR-100 train images and measures throughput (img/s, after one warm-up batch)
    and peak GPU memory (weights + activations);
  * optionally (`--probe-train/--probe-test` > 0) extracts that many train/test images and fits
    a quick linear probe, as an accuracy proxy to compare candidates.

Writes results/phase0/<checkpoint>.json.

    python -m src.select_model --config configs/A.yaml --config-b configs/B.yaml \
        --checkpoint Qwen/Qwen3.5-27B --n 1000 --probe-train 5000 --probe-test 2000
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .common import (ROOT, FeatureExtractor, git_commit, load_cifar100, load_config, load_model,
                     parse_args, to_pil, write_json)
from .probe import DEV, Standardizer, stratified_holdout, topk_acc, train_probe


def run(fx: FeatureExtractor, images: np.ndarray, bs: int, res: int) -> dict[str, np.ndarray]:
    out: dict[str, list] = {}
    for b in range(0, len(images), bs):
        for k, v in fx([to_pil(im, "orig", res) for im in images[b: b + bs]]).items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def quick_probe(x_tr, y_tr, x_te, y_te, seed=0) -> dict:
    x_tr, x_te = (torch.from_numpy(a).float().to(DEV) for a in (x_tr, x_te))
    y_tr, y_te = (torch.from_numpy(a).to(DEV) for a in (y_tr, y_te))
    st = Standardizer(x_tr)
    best = None
    for wd in (1e-2, 1e-1):
        lin = train_probe(st(x_tr), y_tr, 100, 1e-3, wd, 60, 512, seed)
        with torch.no_grad():
            acc = topk_acc(lin(st(x_te)), y_te)
        if best is None or acc["top1"] > best["top1"]:
            best = {**acc, "wd": wd}
    return best


def main():
    args, cfg_a = parse_args(__doc__, lambda p: (
        p.add_argument("--config-b", default=None, help="second variant config (full model)"),
        p.add_argument("--n", type=int, default=1000),
        p.add_argument("--probe-train", type=int, default=0),
        p.add_argument("--probe-test", type=int, default=0)))
    cfgs = [cfg_a]
    if args.config_b:
        cfg_b = load_config(args.config_b)
        cfg_b["model"] = cfg_a["model"]  # same checkpoint for both variants
        cfgs.append(cfg_b)

    torch.cuda.reset_peak_memory_stats()
    free0, total = torch.cuda.mem_get_info()
    t0 = time.time()
    model, processor, info = load_model(cfg_a)
    load_s = time.time() - t0
    weights_gb = torch.cuda.memory_allocated() / 1e9
    report = {"model": info, "gpu": torch.cuda.get_device_name(0), "gpu_total_gb": total / 1e9,
              "load_seconds": round(load_s, 1), "weights_gb": round(weights_gb, 2),
              "variants": {}, "commit": git_commit()}
    print(report)

    train_imgs, train_y = load_cifar100(cfg_a["paths"]["data"], "train")
    test_imgs, test_y = load_cifar100(cfg_a["paths"]["data"], "test")
    for cfg in cfgs:
        fx = FeatureExtractor(model, processor, cfg)
        bs, res = cfg["batch_size"], cfg["resolution"]
        run(fx, train_imgs[:bs], bs, res)  # warm-up (kernel loading, autotuning)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        feats = run(fx, train_imgs[: args.n], bs, res)
        torch.cuda.synchronize()
        dt = time.time() - t
        r = {"n": args.n, "batch_size": bs, "resolution": res, "seconds": round(dt, 1),
             "img_per_s": round(args.n / dt, 1),
             "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
             "dims": {k: v.shape[1] for k, v in feats.items()},
             "layers": [vars(s) for s in fx.specs]}
        if args.probe_train:
            mask = stratified_holdout(train_y, args.probe_train, 0)
            tr = run(fx, train_imgs[mask], bs, res)
            te = run(fx, test_imgs[: args.probe_test], bs, res)
            r["quick_probe"] = {
                "n_train": args.probe_train, "n_test": args.probe_test,
                **{k: quick_probe(tr[k], train_y[mask], te[k], test_y[: args.probe_test])
                   for k in tr}}
        report["variants"][cfg["id"]] = r
        print(cfg["id"], r)

    name = info["checkpoint"].replace("/", "__")
    write_json(ROOT / "results" / "phase0" / f"{name}.json", report)


if __name__ == "__main__":
    main()
