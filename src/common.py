"""Shared pieces: config, CIFAR-100, the frozen Qwen model and the feature extractor."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

# DeepGEMM is fetched from the Hub on every FP8 matmul (hits the API rate limit); Triton is fine.
os.environ.setdefault("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", "1")

ROOT = Path(__file__).resolve().parent.parent
VIEWS = ("orig", "flip")
SPLITS = ("train", "test")


# --------------------------------------------------------------------------- config


def parse_args(description: str, extra=None) -> tuple[argparse.Namespace, dict]:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="YAML in configs/")
    p.add_argument("--checkpoint", default=None, help="override model.checkpoint")
    p.add_argument("--tag", default=None, help="suffix for cache/export dirs (e.g. a run variant)")
    if extra:
        extra(p)
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.checkpoint:
        cfg["model"]["checkpoint"] = args.checkpoint
    if args.tag:
        for k in ("cache", "export"):
            cfg["paths"][k] += f"_{args.tag}"
    return args, cfg


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    for k in ("data", "cache", "export"):
        cfg["paths"][k] = str((ROOT / cfg["paths"][k]).resolve())
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


# --------------------------------------------------------------------------- data


def load_cifar100(data_dir: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Official split, in official order: row i is the image with dataset index i."""
    from torchvision.datasets import CIFAR100

    ds = CIFAR100(data_dir, train=(split == "train"), download=True)
    return ds.data, np.asarray(ds.targets, dtype=np.int64)  # (N,32,32,3) uint8, (N,)


def to_pil(img: np.ndarray, view: str, resolution: int) -> Image.Image:
    """32x32 -> (optional horizontal flip) -> resolution x resolution, bicubic."""
    if view == "flip":
        img = img[:, ::-1]
    elif view != "orig":
        raise ValueError(view)
    return Image.fromarray(np.ascontiguousarray(img)).resize(
        (resolution, resolution), Image.BICUBIC
    )


# --------------------------------------------------------------------------- model


DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32,
          "auto": "auto"}


def load_model(cfg: dict):
    """Frozen VLM + processor. Returns (model, processor, info)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor

    mcfg = cfg["model"]
    ckpt = mcfg["checkpoint"]
    local = snapshot_download(ckpt, revision=mcfg.get("revision"), allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
    processor = _build_processor(local, mcfg.get("processor"))
    model = AutoModelForImageTextToText.from_pretrained(
        local,
        dtype=DTYPES[mcfg.get("dtype", "bfloat16")],
        device_map=mcfg.get("device_map", "cuda"),
        attn_implementation=mcfg.get("attn_implementation", "sdpa"),
    )
    model.eval().requires_grad_(False)
    info = {"checkpoint": ckpt, "snapshot": Path(local).name, "dtype": mcfg.get("dtype"),
            "architecture": type(model).__name__}
    return model, processor, info


def _build_processor(local: str, pcfg: dict | None):
    """AutoProcessor, unless the config asks to assemble it from standard Transformers parts.

    Qwen4 ships its tokenizer/processor as repo code (trust_remote_code); its repo also has a
    standard tokenizer + Jinja template in tokenizer-compat/ and a standard Qwen2-VL image
    processor, which together with Qwen3VLProcessor need no remote code:
        processor: {tokenizer_subfolder: tokenizer-compat}
    """
    from transformers import (AutoImageProcessor, AutoProcessor, AutoTokenizer, Qwen3VLProcessor,
                              Qwen3VLVideoProcessor)

    if not pcfg and (Path(local) / "tokenizer-compat").is_dir() and \
            "auto_map" in json.loads((Path(local) / "preprocessor_config.json").read_text()):
        pcfg = {"tokenizer_subfolder": "tokenizer-compat"}  # never run the repo's own code
    if not pcfg:
        return AutoProcessor.from_pretrained(local)
    tok_dir = str(Path(local) / pcfg["tokenizer_subfolder"])
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    image_processor = AutoImageProcessor.from_pretrained(local)
    template = (Path(tok_dir) / "chat_template.jinja").read_text()
    return Qwen3VLProcessor(image_processor=image_processor, tokenizer=tokenizer,
                            video_processor=Qwen3VLVideoProcessor(),  # unused: images only
                            chat_template=template)


def base_model(model):
    """The *Model inside *ForConditionalGeneration (has .visual and .language_model)."""
    return model.model if hasattr(model, "model") and hasattr(model.model, "visual") else model


# --------------------------------------------------------------------------- extraction


@dataclass
class LayerSpec:
    name: str     # short id stored in meta.json
    module: str   # dotted path inside the base model, e.g. visual.blocks.8
    pool: str     # mean | last | image_mean

    @classmethod
    def from_cfg(cls, d: dict) -> LayerSpec:
        return cls(name=d.get("name", d["module"]), module=d["module"], pool=d["pool"])


def _first_tensor(out):
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state
    if isinstance(out, (tuple, list)):
        return out[0]
    raise TypeError(type(out))


class FeatureExtractor:
    """Runs the frozen VLM on a batch of PIL images and returns one pooled vector per
    image for each configured layer (forward hooks, so it does not depend on the
    model's own output_hidden_states plumbing)."""

    def __init__(self, model, processor, cfg: dict):
        self.model = model
        self.processor = processor
        self.variant = cfg["variant"]  # encoder | full
        self.resolution = cfg["resolution"]
        self.base = base_model(model)
        self.layers = [self._resolve(LayerSpec.from_cfg(d)) for d in cfg["layers"]]
        self.extra = [self._resolve(LayerSpec.from_cfg(d)) for d in cfg.get("extra_features", [])]
        self.device = next(self.base.visual.parameters()).device
        self.hidden = getattr(getattr(model.config, "text_config", model.config),
                              "hidden_size", None)
        self.image_token_id = getattr(model.config, "image_token_id", None)
        if self.variant == "full":
            msgs = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": cfg["prompt"]}]}]
            tmpl_kwargs = cfg.get("chat_template_kwargs", {})
            self.text = processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **tmpl_kwargs)

    def _resolve(self, spec: LayerSpec) -> LayerSpec:
        """`visual.blocks[0.33]` -> `visual.blocks.9`: a fractional index is a relative depth,
        so one config works for checkpoints with different numbers of layers."""
        m = re.fullmatch(r"(.+)\[(\d*\.\d+)\]", spec.module)
        if m:
            seq = self.base.get_submodule(m.group(1))
            idx = min(len(seq) - 1, round(float(m.group(2)) * len(seq)))
            spec = LayerSpec(spec.name, f"{m.group(1)}.{idx}", spec.pool)
        self.base.get_submodule(spec.module)  # fail early on a typo
        return spec

    @property
    def specs(self) -> list[LayerSpec]:
        return self.layers + self.extra

    def _inputs(self, images):
        ip_kwargs = dict(do_resize=False)  # images are already resolution x resolution
        if self.variant == "encoder":
            enc = self.processor.image_processor(images=images, return_tensors="pt", **ip_kwargs)
        else:
            enc = self.processor(text=[self.text] * len(images), images=images,
                                 return_tensors="pt", padding=False, images_kwargs=ip_kwargs)
        return {k: v.to(self.device) for k, v in enc.items()}

    def _pool(self, t: torch.Tensor, spec: LayerSpec, batch: int, img_mask):
        t = t.float()
        if t.dim() == 2:  # vision tower: (total_tokens, d), images concatenated
            t = t.reshape(batch, -1, t.shape[-1])
        if t.shape[0] != batch:
            raise RuntimeError(f"{spec.module}: unexpected shape {tuple(t.shape)}")
        # Hyper-connection models (Qwen4) carry hc_count residual streams side by side.
        if self.hidden and t.shape[-1] != self.hidden and t.shape[-1] % self.hidden == 0 \
                and spec.module.startswith("language_model"):
            t = t.reshape(*t.shape[:-1], -1, self.hidden).mean(-2)
        if spec.pool == "mean":
            return t.mean(1)
        if spec.pool == "last":
            return t[:, -1]
        if spec.pool == "image_mean":
            m = img_mask.unsqueeze(-1).float()
            return (t * m).sum(1) / m.sum(1)
        raise ValueError(spec.pool)

    @torch.no_grad()
    def __call__(self, images) -> dict[str, np.ndarray]:
        inputs = self._inputs(images)
        captured: dict[str, torch.Tensor] = {}
        handles = []
        for spec in self.specs:
            mod = self.base.get_submodule(spec.module)
            handles.append(mod.register_forward_hook(
                lambda _m, _i, out, key=spec.name: captured.__setitem__(key, _first_tensor(out))))
        try:
            if self.variant == "encoder":
                dtype = next(self.base.visual.parameters()).dtype
                self.base.visual(inputs["pixel_values"].to(dtype), grid_thw=inputs["image_grid_thw"])
                img_mask = None
            else:
                self.base(**inputs, use_cache=False)
                img_mask = inputs["input_ids"] == self.image_token_id
        finally:
            for h in handles:
                h.remove()
        b = len(images)
        return {s.name: self._pool(captured[s.name], s, b, img_mask).cpu().numpy().astype(np.float16)
                for s in self.specs}


@contextmanager
def cuda_peak():
    """Peak GPU memory (GB) allocated by torch inside the block."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    box = {}
    yield box
    torch.cuda.synchronize()
    box["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
