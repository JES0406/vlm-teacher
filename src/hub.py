"""Build (and optionally upload) the Hugging Face model repo: the linear heads + model card.

The repo holds only what was trained here — one linear layer per variant — plus everything needed
to rebuild the features: base checkpoint and snapshot, layer, pooling, resolution and prompt.

    python -m src.hub --out hub                      # build hub/ from exports/A and exports/B
    python -m src.hub --out hub --push <user>/<repo> # ... and upload it
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from .common import ROOT, write_json

VARIANTS = {"A": "encoder", "B": "full"}
GITHUB = "https://github.com/JES0406/vlm-teacher"


def cifar100_classes(data_dir: Path) -> list[str]:
    from torchvision.datasets import CIFAR100

    return CIFAR100(str(data_dir), train=False, download=True).classes


def acc_mean_std(variant: str, split: str, k: str, tag: str | None = None) -> tuple[float, float]:
    import numpy as np

    run = variant + (f"_{tag}" if tag else "")
    runs = [json.loads((ROOT / "results" / f"probe_{run}_seed0.json").read_text())]
    runs += [json.loads((ROOT / "results" / "probe_seeds" / f"{run}_seed{s}.json").read_text())
             for s in (1, 2)]
    a = np.array([r["accuracy"][split][k] for r in runs])
    return float(a.mean()), float(a.std(ddof=1))


def build(out: Path, tag: str | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    classes = cifar100_classes(ROOT / "data")
    summary = {}
    for vid, name in VARIANTS.items():
        exp = ROOT / "exports" / (vid + (f"_{tag}" if tag else ""))
        meta = json.loads((exp / "meta.json").read_text())
        probe = torch.load(exp / "probe.pt")
        d = out / name
        d.mkdir(exist_ok=True)
        save_file({"weight": probe["weight"].contiguous(), "bias": probe["bias"].contiguous()},
                  d / "head.safetensors")
        last = meta["layer_pairs"][-1]
        t1, t1s = acc_mean_std(vid, "test_orig", "top1", tag)
        t5, t5s = acc_mean_std(vid, "test_orig", "top5", tag)
        cfg = {
            "variant": name,
            "base_model": meta["checkpoint"],
            "base_model_revision": meta["checkpoint_snapshot"],
            "dtype": meta["dtype"],
            "resolution": meta["resolution"],
            "resize": "bicubic",
            "input_layer": {k: last[k] for k in ("module", "pool", "dim")},
            "prompt": meta["prompt"],
            "head": "logits = features @ weight.T + bias  (raw features; standardisation folded in)",
            "num_classes": len(classes),
            "id2label": dict(enumerate(classes)),
            "cifar100_test": {"top1": round(t1, 2), "top1_std": round(t1s, 2),
                              "top5": round(t5, 2), "top5_std": round(t5s, 2), "seeds": 3},
            "probe_hparams": meta["probe"]["best_hparams"],
            "code": GITHUB,
            "code_commit": meta["commit"],
        }
        write_json(d / "config.json", cfg)
        em = json.loads((ROOT / "cache" / exp.name / "extract_meta.json").read_text())
        summary[name] = {**cfg, "_extract_min": sum(v["seconds"] for v in em["stats"].values()) / 60}
    (out / "README.md").write_text(card(summary, quant_note(summary["encoder"]["base_model"])))
    shutil.copy(ROOT / "LICENSE", out / "LICENSE") if (ROOT / "LICENSE").exists() else None
    return summary


def quant_note(ckpt: str) -> str:
    from huggingface_hub import snapshot_download

    q = json.loads((Path(snapshot_download(ckpt, allow_patterns=["config.json"])) / "config.json")
                   .read_text()).get("quantization_config")
    if not q:
        return ""
    return (f"The base checkpoint is quantized ({q['quant_method']}) in the language model only; "
            "its vision encoder is kept in bf16, so the `encoder/` head runs at full precision.")


def card(s: dict, note: str = "") -> str:
    e, f = s["encoder"]["cifar100_test"], s["full"]["cifar100_test"]
    base = s["encoder"]["base_model"]
    short = base.split("/")[-1].replace("-FP8", "")
    de, df = s["encoder"]["input_layer"]["dim"], s["full"]["input_layer"]["dim"]
    slug = short.lower() + "-cifar100-linear-probe"
    return f"""---
license: apache-2.0
base_model: {base}
library_name: pytorch
pipeline_tag: image-classification
datasets:
- uoft-cs/cifar100
metrics:
- accuracy
tags:
- linear-probe
- cifar-100
- knowledge-distillation
- qwen3.5
model-index:
- name: {slug}
  results:
  - task: {{type: image-classification}}
    dataset: {{name: CIFAR-100, type: uoft-cs/cifar100, split: test}}
    metrics:
    - {{type: accuracy, name: top-1 (vision encoder), value: {e['top1']}}}
    - {{type: accuracy, name: top-5 (vision encoder), value: {e['top5']}}}
    - {{type: accuracy, name: top-1 (full model), value: {f['top1']}}}
    - {{type: accuracy, name: top-5 (full model), value: {f['top5']}}}
---

# {short} as a CIFAR-100 classifier (linear probe)

Can an LLM be used as a classifier? Here **{short} stays frozen** (no fine-tuning, no LoRA)
and only **one linear layer of 100 outputs** is trained on top of its features. This repo holds
those linear heads; the base weights are the official
[`{base}`](https://huggingface.co/{base}). {note}

| Head | Features | CIFAR-100 test top-1 | top-5 |
| --- | --- | --- | --- |
| `encoder/` | vision encoder only: mean of the merger's output tokens (d = {de}) | **{e['top1']:.2f} ± {e['top1_std']:.2f}** | **{e['top5']:.2f} ± {e['top5_std']:.2f}** |
| `full/` | full model: last-token hidden state of the LLM's last layer, prompt *"What object is in this image?"* (d = {df}) | {f['top1']:.2f} ± {f['top1_std']:.2f} | {f['top5']:.2f} ± {f['top5_std']:.2f} |

Mean ± std over 3 probe seeds. Images are CIFAR-100's 32×32, upscaled to 224×224 (bicubic).
The full model does not beat its own vision encoder: for classification the language layers
add nothing.

These heads are the **teacher** of a knowledge-distillation project (classic KD and TopKD,
*Do Topological Characteristics Help in Knowledge Distillation?*, ICML 2024) into small
CIFAR ResNets.

## Use

The head is a plain linear layer on the raw (unnormalised) features:
`logits = features @ weight.T + bias`. Feature extraction (which layer, pooling, preprocessing)
is in [the code repo]({GITHUB}); end to end:

```bash
git clone {GITHUB} && cd vlm-teacher && uv sync
uv run python -m src.predict --head encoder path/to/image.png   # top-5 CIFAR-100 classes
```

Each folder's `config.json` has the base model revision, the exact layer and pooling, the
prompt, the class names and the probe's hyperparameters.

## Training

- Features: one frozen pass over CIFAR-100 train/test, original and horizontally flipped.
- Probe: AdamW, one-cycle cosine, cross-entropy on standardised features (folded into the saved
  weights); lr and weight decay chosen on 5,000 held-out train images, then retrained on all 50,000.
- Hardware: one H200 MIG slice (71 GB). Feature extraction: ~{s['encoder']['_extract_min']:.0f} min
  (encoder) / ~{s['full']['_extract_min']:.0f} min (full model) for 120k images; the probe trains
  in about a minute.

## License

Apache 2.0, like the base model.
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="hub")
    p.add_argument("--push", default=None, help="<user>/<repo> to upload to")
    p.add_argument("--tag", default=None, help="exports/<A|B>_<tag> instead of exports/<A|B>")
    args = p.parse_args()
    out = ROOT / args.out
    summary = build(out, args.tag)
    print(json.dumps({k: v["cifar100_test"] for k, v in summary.items()}, indent=1))
    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.push, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.push, repo_type="model",
                          commit_message=f"Linear heads for {summary['encoder']['base_model']} on CIFAR-100")
        print(f"https://huggingface.co/{args.push}")


if __name__ == "__main__":
    main()
