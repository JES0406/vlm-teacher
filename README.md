# vlm-teacher

A frozen Qwen multimodal model + a 100-class linear probe, used as a **teacher** for knowledge
distillation on CIFAR-100. This repo covers phases 0–2 of the PRD *Teacher Qwen-VL para TopKD en
CIFAR-100*: choose the checkpoint, cache features in one pass, train the linear probe, and export
logits + features for [TopKD-imat](https://github.com/JES0406/TopKD-imat)'s `CachedTeacher`.
TopKD-imat never loads the VLM nor imports this code; it only reads `exports/<id>/`.

| Variant | Config | Features fed to the probe |
| --- | --- | --- |
| **A** (T1) | `configs/A.yaml` | vision encoder only: mean of the merger's output tokens |
| **B** (T2) | `configs/B.yaml` | full model: last-token hidden state of the LLM's last layer (replaces the LM head), prompt *"What object is in this image?"* |

The chosen checkpoint and why are in [`notes/phase0_model_selection.md`](notes/phase0_model_selection.md).

## Setup

```bash
uv sync                       # Python 3.11, torch, transformers 5.27.1
uv run hf download <checkpoint>   # once; the checkpoint name is in the config
export HF_HUB_OFFLINE=1       # after downloading: avoids Hub API calls (rate limit) at load time
```

CIFAR-100 is downloaded to `data/` by torchvision on first use.

## Run (per variant: A, B)

```bash
uv run python -m src.select_model --config configs/A.yaml --config-b configs/B.yaml \
    --checkpoint Qwen/Qwen3.5-27B --n 1000 --probe-train 5000 --probe-test 2000   # phase 0
uv run python -m src.extract --config configs/A.yaml   # phase 1: cache/A/, resumable
uv run python -m src.probe   --config configs/A.yaml   # phase 2: grid search, retrain, logits
uv run python -m src.export  --config configs/A.yaml   # exports/A/ + meta.json, validated
```

`--checkpoint` overrides the config's model; `--tag x` writes to `cache/<id>_x` / `exports/<id>_x`;
`extract --limit N` is a smoke test on the first N images.

Extraction writes shards of `batch_size * save_every` images to `cache/<id>/<split>_<view>/shards/`
and skips existing shards when relaunched, so an interrupted run resumes where it stopped.

## Classify an image

```bash
uv run python -m src.predict --head encoder img.png              # heads from hub/ (src.hub)
uv run python -m src.predict --head encoder --repo <user>/<repo> img.png   # heads from the Hub
```

The image is reduced to 32×32 first, like CIFAR-100, then follows the training path. Prints the
top-5 classes. `python -m src.hub --out hub [--push <user>/<repo>]` builds the Hugging Face repo
(linear heads in safetensors, per-head config with base revision, layer, pooling and labels,
and the model card).

## Design choices

- **Preprocessing.** 32×32 → `resolution` (224) with PIL bicubic, then the Qwen processor's
  normalisation with `do_resize=False`. 224 = 7 × (patch 16 × merge 2), so the image is exactly
  14×14 patches → 49 visual tokens.
- **Views.** `orig` and `flip` (horizontal flip of the 32×32 image, then resize), for train and
  test, so the student can be trained with flip augmentation against matching teacher outputs.
- **Layer Pairs.** Three per variant (the CIFAR ResNets have three stages), shallowest first; the
  last one is the probe input. Layers are given as relative depths (`visual.blocks[0.33]`), so a
  config is valid for any checkpoint size; the resolved module names go to `meta.json`.
  Intermediate vision blocks are mean-pooled over tokens; intermediate LLM layers use the last
  token, like the final feature. Variant B also stores the mean of the image tokens at the last
  layer in `exports/B/extra/` (not part of the contract).
- **Probe.** Linear d → 100, AdamW + one-cycle cosine, cross-entropy, on standardised features.
  lr × wd chosen on 5k stratified train images (50 per class, seed 0), then retrained on all 50k;
  train uses both views. The saved probe has the standardisation folded in, so
  `logits = features_pair2 @ W.T + b` on the raw exported features.
- **Qwen4 without remote code.** If a repo's processor needs `trust_remote_code` and ships a
  `tokenizer-compat/` folder (Qwen4), `load_model` builds the processor from standard parts
  instead; the repo's own code is never run.
- Everything runs under `torch.no_grad()`, `model.eval()`, frozen weights.

## Export contract (`exports/<id>/`)

| File | dtype, shape |
| --- | --- |
| `logits_{train,test}_{orig,flip}.npy` | float32 (N, 100); row i = official CIFAR-100 index i |
| `features_pair{0,1,2}_{train,test}_{orig,flip}.npy` | float16 (N, d_k), shallow → deep; pair 2 = probe input |
| `labels_{train,test}.npy` | int64 (N,) |
| `probe.pt` | `{"weight": (100, d), "bias": (100,)}` |
| `meta.json` | checkpoint + snapshot, resolution, layer pairs, probe accuracy, commits |

The same files are also hard-linked into the layout TopKD-imat's `CachedTeacher` reads
(`manifest.json` + `{train,test}/{orig,flip}/{logits,pair_<k>}.npy`, format
`topkd-teacher-export` v1, branch `refactor/libreria-limpia`), so the export directory is passed
as is:

```bash
cd TopKD-imat && uv run python -m topkd_imat.training.run --condition KD+Top \
    --supervision label-supervised --init scratch --dataset CIFAR-100 --student resnet8x4 \
    --random-crop off --teacher ../vlm-teacher/exports/A
```

`src.export` checks shapes, dtypes, label order against torchvision's CIFAR-100, and that the
logits equal the probe applied to the last pair's features.

## Results

See [`results/`](results/) (phase-0 measurements, probe metrics) and
[`notes/`](notes/).
