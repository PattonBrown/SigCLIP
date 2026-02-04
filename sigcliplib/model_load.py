"""Model loading for SigCLIP.

`load(model_id, device)` returns:
- model: SigLIPBackbone wrapper (with AdaptCLIP-compatible APIs)
- preprocess: torchvision transform for images (mean/std aligned with SigLIP defaults)
"""

from __future__ import annotations

import warnings
from typing import List, Tuple

import torch

from .backbone import SigLIPBackbone, SigLIPBackboneInfo
from .constants import DEFAULT_FEATURE_LAYERS, RECOMMENDED_MODELS, SIGLIP_MEAN, SIGLIP_STD
from .transform import image_transform


def available_models() -> List[str]:
    return list(RECOMMENDED_MODELS)


def _infer_defaults_from_config(cfg) -> Tuple[int, int, int, int, int, int]:
    """Return image_size, patch_size, num_layers, vision_hidden, projection_dim, text_hidden."""
    # SigLIP config structure differs between versions; guard everything.
    vision_cfg = getattr(cfg, "vision_config", None) or getattr(cfg, "vision", None) or getattr(cfg, "vision_model", None)
    text_cfg = getattr(cfg, "text_config", None) or getattr(cfg, "text", None) or getattr(cfg, "text_model", None)

    image_size = getattr(vision_cfg, "image_size", None) or getattr(vision_cfg, "image_resolution", None) or getattr(vision_cfg, "img_size", None) or 384
    patch_size = getattr(vision_cfg, "patch_size", None) or 16
    num_layers = getattr(vision_cfg, "num_hidden_layers", None) or getattr(vision_cfg, "layers", None) or 24
    vision_hidden = getattr(vision_cfg, "hidden_size", None) or getattr(vision_cfg, "width", None) or 1024

    projection_dim = getattr(cfg, "projection_dim", None) or getattr(cfg, "embed_dim", None) or 768

    text_hidden = getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "width", None) or projection_dim
    max_text_len = getattr(text_cfg, "max_position_embeddings", None) or getattr(cfg, "max_position_embeddings", None) or 64
    return int(image_size), int(patch_size), int(num_layers), int(vision_hidden), int(projection_dim), int(text_hidden), int(max_text_len)


def load(model_id: str, device: str = "cuda"):
    try:
        from transformers import AutoConfig, AutoTokenizer, AutoModel
    except Exception as e:
        raise ImportError("Please install transformers: pip install transformers sentencepiece") from e

    # Prefer explicit SigLIP classes when present (different transformer versions)
    SiglipModel = None
    Siglip2Model = None
    try:
        from transformers import SiglipModel as _SiglipModel
        SiglipModel = _SiglipModel
    except Exception:
        pass
    try:
        from transformers import Siglip2Model as _Siglip2Model
        Siglip2Model = _Siglip2Model
    except Exception:
        pass

    cfg = AutoConfig.from_pretrained(model_id)
    model_type = getattr(cfg, "model_type", "") or ""

    if model_type == "siglip" and SiglipModel is not None:
        hf_model = SiglipModel.from_pretrained(model_id)
    elif model_type == "siglip2" and Siglip2Model is not None:
        hf_model = Siglip2Model.from_pretrained(model_id)
    else:
        # fallback
        hf_model = AutoModel.from_pretrained(model_id, trust_remote_code=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)

    image_size, patch_size, num_layers, vision_hidden, projection_dim, text_hidden, max_text_len = _infer_defaults_from_config(hf_model.config)

    info = SigLIPBackboneInfo(
        model_id=model_id,
        image_size=image_size,
        patch_size=patch_size,
        num_layers=num_layers,
        hidden_size=vision_hidden,
        projection_dim=projection_dim,
        text_hidden_size=text_hidden,
        max_text_len=max_text_len,
    )

    model = SigLIPBackbone(hf_model, tokenizer, info)
    model.to(device)
    model.eval()

    preprocess = image_transform(image_size=image_size, is_train=False, mean=SIGLIP_MEAN, std=SIGLIP_STD)
    return model, preprocess


def default_feature_layers(num_layers: int) -> List[int]:
    if num_layers in DEFAULT_FEATURE_LAYERS:
        return DEFAULT_FEATURE_LAYERS[num_layers]
    # fallback: 4 evenly-spaced layers (1..num_layers)
    return [max(1, num_layers // 4), max(1, num_layers // 2), max(1, (3 * num_layers) // 4), num_layers]
