"""Classify images with frozen Qwen3.5-27B + a CIFAR-100 linear head.

The image is first reduced to 32x32 (the probe was trained on CIFAR-100's 32x32 images, upscaled)
and then goes through exactly the same path as in training.

    python -m src.predict --head encoder img1.png [img2.jpg ...]
    python -m src.predict --head full --repo <user>/<repo> img.png   # head from the Hub
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from .common import ROOT, FeatureExtractor, load_config, load_model, to_pil

CONFIGS = {"encoder": "configs/A.yaml", "full": "configs/B.yaml"}


def load_head(head: str, repo: str | None) -> tuple[dict, dict]:
    if repo:
        from huggingface_hub import hf_hub_download

        w = hf_hub_download(repo, f"{head}/head.safetensors")
        c = hf_hub_download(repo, f"{head}/config.json")
    else:
        w, c = ROOT / "hub" / head / "head.safetensors", ROOT / "hub" / head / "config.json"
    return load_file(str(w)), json.loads(Path(c).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+")
    p.add_argument("--head", choices=CONFIGS, default="encoder")
    p.add_argument("--repo", default=None, help="Hugging Face repo with the heads (default: hub/)")
    p.add_argument("--topk", type=int, default=5)
    args = p.parse_args()

    head, hcfg = load_head(args.head, args.repo)
    cfg = load_config(ROOT / CONFIGS[args.head])
    cfg["model"]["checkpoint"] = hcfg["base_model"]
    cfg["model"]["revision"] = hcfg["base_model_revision"]
    model, processor, _ = load_model(cfg)
    fx = FeatureExtractor(model, processor, cfg)
    feat = cfg["layers"][-1]["name"]

    imgs = [np.asarray(Image.open(f).convert("RGB").resize((32, 32), Image.BICUBIC))
            for f in args.images]
    x = torch.from_numpy(fx([to_pil(im, "orig", cfg["resolution"]) for im in imgs])[feat]).float()
    probs = (x @ head["weight"].T + head["bias"]).softmax(1)
    for f, pr in zip(args.images, probs):
        top = pr.topk(args.topk)
        print(f, "  ".join(f"{hcfg['id2label'][str(i)]} {v:.1%}"
                            for v, i in zip(top.values.tolist(), top.indices.tolist())))


if __name__ == "__main__":
    main()
