"""Adapters and utilities (ported from AdaptCLIP).

This file intentionally keeps the same public API as AdaptCLIP:
- TextualAdapter
- VisualAdapter
- PQAdapter
- fusion_fun

The big difference: TextualAdapter is implemented for HuggingFace SigLIP/SigLIP2.
It returns learnable prompt embeddings + token ids (for attention_mask construction).

Fixes in this version:
1) SigLIP vision tokens may NOT contain CLS token (often only patch tokens).
   We therefore remove CLS only if present (N == n_patch + 1).
2) HF text model expects inputs_embeds: [B, L, D]. Prompt tensors are forced into this format.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Token utilities for SigLIP (CLS may be absent)
# -------------------------
def _expected_num_patches(img_size: int, patch_size: int) -> int:
    side = img_size // patch_size
    return side * side


def strip_cls_if_present_tokens(x: torch.Tensor, img_size: int, patch_size: int) -> torch.Tensor:
    """Return patch tokens in (B, N, *) format; drop CLS only if present."""
    n_patch = _expected_num_patches(img_size, patch_size)
    if x.dim() < 2:
        raise ValueError(f"Expected tensor with token dimension, got {tuple(x.shape)}")
    n = x.shape[1]
    if n == n_patch + 1:
        return x[:, 1:, ...]
    if n == n_patch:
        return x
    raise RuntimeError(
        f"Token length mismatch: N={n}, expected {n_patch} (no CLS) or {n_patch + 1} (with CLS). "
        f"img_size={img_size}, patch_size={patch_size}"
    )


def strip_cls_if_present_channels_first(x: torch.Tensor, img_size: int, patch_size: int) -> torch.Tensor:
    """Return patch tokens for (B, C, N) tensors; drop CLS only if present."""
    n_patch = _expected_num_patches(img_size, patch_size)
    if x.dim() != 3:
        raise ValueError(f"Expected (B, C, N) tensor, got {tuple(x.shape)}")
    n = x.shape[2]
    if n == n_patch + 1:
        return x[:, :, 1:]
    if n == n_patch:
        return x
    raise RuntimeError(
        f"Token length mismatch: N={n}, expected {n_patch} (no CLS) or {n_patch + 1} (with CLS). "
        f"img_size={img_size}, patch_size={patch_size}"
    )


# -------------------------
# Fusion utils (same as AdaptCLIP)
# -------------------------
def harmonic_mean(tensor_list):
    stacked_tensors = torch.stack(tensor_list)
    reciprocal_tensors = 1.0 / stacked_tensors
    reciprocal_sum = torch.sum(reciprocal_tensors, dim=0)
    n = stacked_tensors.size(0)
    h_mean = n / reciprocal_sum
    return h_mean


def average_mean(tensor_list):
    stacked_tensors = torch.stack(tensor_list)
    return torch.mean(stacked_tensors, dim=0)


def fusion_fun(tensor_list, fusion_type="harmonic_mean"):
    if fusion_type == "harmonic_mean":
        return harmonic_mean(tensor_list)
    elif fusion_type == "average_mean":
        return average_mean(tensor_list)
    else:
        raise ValueError(f"fusion_type must be 'harmonic_mean' or 'average_mean', got {fusion_type}")


# -------------------------
# Similarity utils (same as AdaptCLIP)
# -------------------------
def get_similarity_map(sm, shape):
    side = int(sm.shape[1] ** 0.5)
    sm = sm.reshape(sm.shape[0], side, side, -1).permute(0, 3, 1, 2)
    sm = torch.nn.functional.interpolate(sm, shape, mode="bilinear")
    sm = sm.permute(0, 2, 3, 1)
    return sm


def compute_similarity(image_features, text_features, t=2):
    prob_1 = image_features[:, :1, :] @ text_features.t()
    b, n_t, n_i, c = image_features.shape[0], text_features.shape[0], image_features.shape[1], image_features.shape[2]
    feats = image_features.reshape(b, n_i, 1, c) * text_features.reshape(1, 1, n_t, c)
    similarity = feats.sum(-1)
    return (similarity / 0.07).softmax(-1), prob_1


def compute_norm_similarity(image_features, disc_features):
    b, n_t, n_i, c = image_features.shape[0], disc_features.shape[0], image_features.shape[1], image_features.shape[2]
    feats = image_features.reshape(b, n_i, 1, c) * disc_features.reshape(b, 1, n_t, c)
    similarity = feats.sum(-1)
    return similarity


# -------------------------
# Lightweight ResMLP (same as AdaptCLIP)
# -------------------------
class ResMLP(nn.Module):
    def __init__(self, c_in, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c_in, c_in // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c_in // reduction, c_in, bias=False),
        )

    def forward(self, x):
        return x + self.fc(x)


# -------------------------
# Textual adapter (SigLIP version, compatible with AdaptCLIP caller)
# -------------------------
class TextualAdapter(nn.Module):
    """Learnable prompt tokens (normal/anomaly) + static prompt features.

    IMPORTANT:
    - UNIVERSAL (class-agnostic) prompt learning, consistent with AdaptCLIP code
      where learnable prompts do not include the class name.
    """

    def __init__(self, model, img_size: int, prompt_length: int):
        super().__init__()
        self.img_size = img_size
        self.n_ctx = int(prompt_length)

        self.learn_normal_list = ["{}"]
        self.learn_anomaly_list = ["{}"]

        self.static_normal_list = [
            "{}",
            "flawless {}",
            "perfect {}",
            "unblemished {}",
            "{} without flaw",
            "{} without defect",
            "{} without damage",
        ]
        self.static_anomaly_list = [
            "damaged {}",
            "{} with flaw",
            "{} with defect",
            "{} with damage",
        ]
        self.template_list = [
            "a cropped photo of the {}.",
            "a close-up photo of a {}.",
            "a close-up photo of the {}.",
            "a bright photo of a {}.",
            "a bright photo of the {}.",
            "a dark photo of the {}.",
            "a dark photo of a {}.",
            "a jpeg corrupted photo of the {}.",
            "a jpeg corrupted photo of the {}.",
            "a blurry photo of the {}.",
            "a blurry photo of a {}.",
            "a photo of a {}.",
            "a photo of the {}.",
            "a photo of a small {}.",
            "a photo of the small {}.",
            "a photo of a large {}.",
            "a photo of the large {}.",
            "a photo of the {} for visual inspection.",
            "a photo of a {} for visual inspection.",
            "a photo of the {} for anomaly detection.",
            "a photo of a {} for anomaly detection.",
        ]

        # HF tokenizer + embedding layer
        self.tokenizer = model.tokenizer

        text_model = getattr(model.hf_model, "text_model", None) or getattr(model.hf_model, "text", None)
        if text_model is None:
            raise AttributeError("Backbone has no text_model/text.")
        embed_layer = text_model.get_input_embeddings()
        ctx_dim = embed_layer.embedding_dim

        # Create learnable context tokens (pos/neg)
        # NOTE: HF expects inputs_embeds: [B, L, D]
        self.ctx_pos = nn.Parameter(torch.empty(1, self.n_ctx, ctx_dim))
        self.ctx_neg = nn.Parameter(torch.empty(1, self.n_ctx, ctx_dim))
        nn.init.normal_(self.ctx_pos, std=0.02)
        nn.init.normal_(self.ctx_neg, std=0.02)

        # Build a "skeleton" input_ids: [BOS] + (n_ctx placeholders) + "." + [EOS] + PAD...
        max_len = getattr(model.info, "max_text_len", None) or getattr(text_model.config, "max_position_embeddings", 64)
        self.max_len = int(max_len)

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        bos_id = (
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else (self.tokenizer.cls_token_id if getattr(self.tokenizer, "cls_token_id", None) is not None else pad_id)
        )
        eos_id = (
            self.tokenizer.eos_token_id
            if self.tokenizer.eos_token_id is not None
            else (self.tokenizer.sep_token_id if getattr(self.tokenizer, "sep_token_id", None) is not None else pad_id)
        )

        # Tokenize "." without adding special tokens
        dot_ids = self.tokenizer(".", add_special_tokens=False)["input_ids"]
        dot_ids = dot_ids[: max(1, min(4, len(dot_ids)))]  # keep short

        def build_ids():
            ids = torch.full((self.max_len,), pad_id, dtype=torch.long)
            ids[0] = bos_id
            start = 1 + self.n_ctx
            end = min(self.max_len - 1, start + len(dot_ids))
            ids[start:end] = torch.tensor(dot_ids[: end - start], dtype=torch.long)
            eos_pos = min(self.max_len - 1, end)
            ids[eos_pos] = eos_id
            return ids

        self.tokenized_prompts_pos = build_ids().unsqueeze(0)  # [1, L]
        self.tokenized_prompts_neg = build_ids().unsqueeze(0)

        # Precompute prefix/suffix embeddings from the skeleton input ids
        with torch.no_grad():
            emb_pos = embed_layer(self.tokenized_prompts_pos)
            emb_neg = embed_layer(self.tokenized_prompts_neg)

        # prefix: BOS token embedding at position 0
        self.register_buffer("token_prefix_pos", emb_pos[:, :1, :], persistent=False)  # [1,1,D]
        self.register_buffer("token_prefix_neg", emb_neg[:, :1, :], persistent=False)
        # suffix: everything after BOS + n_ctx placeholders
        self.register_buffer("token_suffix_pos", emb_pos[:, 1 + self.n_ctx :, :], persistent=False)  # [1, L-1-n_ctx, D]
        self.register_buffer("token_suffix_neg", emb_neg[:, 1 + self.n_ctx :, :], persistent=False)

        self.static_text_features = None

    def forward(self):
        """Return learnable prompt embeddings + token ids.

        prompts: Tensor[2, L, D] where first row is normal prompt and second is anomaly prompt.
        tokenized_prompts: LongTensor[2, L] used to build attention_mask.
        """
        ctx_pos = self.ctx_pos
        ctx_neg = self.ctx_neg
        if ctx_pos.dim() == 2:
            ctx_pos = ctx_pos.unsqueeze(0)
        if ctx_neg.dim() == 2:
            ctx_neg = ctx_neg.unsqueeze(0)

        # [1, L, D]
        prompts_pos = torch.cat([self.token_prefix_pos, ctx_pos, self.token_suffix_pos], dim=1)
        prompts_neg = torch.cat([self.token_prefix_neg, ctx_neg, self.token_suffix_neg], dim=1)

        # [2, L, D]
        prompts = torch.cat([prompts_pos, prompts_neg], dim=0)
        tokenized_prompts = torch.cat([self.tokenized_prompts_pos, self.tokenized_prompts_neg], dim=0).to(prompts.device)
        return prompts, tokenized_prompts

    def prompt(self):
        # Use "object" to keep universal prompts consistent with AdaptCLIP code
        norm_state = [s.format("object") for s in self.static_normal_list]
        abnormal_state = [s.format("object") for s in self.static_anomaly_list]
        normal_desc = [tmpl.format(s) for s in norm_state for tmpl in self.template_list]
        abnormal_desc = [tmpl.format(s) for s in abnormal_state for tmpl in self.template_list]
        return normal_desc, abnormal_desc

    def prepare_static_text_feature(self, model):
        normal_desc, abnormal_desc = self.prompt()
        normal_tok = self.tokenizer(normal_desc, padding=True, truncation=True, return_tensors="pt")
        abnormal_tok = self.tokenizer(abnormal_desc, padding=True, truncation=True, return_tensors="pt")

        device = next(self.parameters()).device
        normal_ids = normal_tok["input_ids"].to(device)
        abnormal_ids = abnormal_tok["input_ids"].to(device)

        with torch.no_grad():
            normal_feats = model.encode_text(normal_ids).float()
            abnormal_feats = model.encode_text(abnormal_ids).float()

        avg_normal = normal_feats.mean(dim=0, keepdim=True)
        avg_abnormal = abnormal_feats.mean(dim=0, keepdim=True)
        self.static_text_features = torch.cat([avg_normal, avg_abnormal], dim=0)

    def compute_global_local_score(self, query_feats, query_patch_feats, text_features):
        text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)  # [1,2,D]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        query_feats = query_feats / query_feats.norm(dim=-1, keepdim=True)
        text_probs = query_feats.unsqueeze(1) @ text_features.permute(0, 2, 1)
        text_probs = text_probs[:, 0, ...] / 0.07

        patch_feature = query_patch_feats[-1]
        patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
        similarity, _ = compute_similarity(patch_feature, text_features[0])

        # SigLIP may have NO CLS token; only drop first token if N-1 is a perfect square.
        n_tok = similarity.shape[1]
        side = int(n_tok ** 0.5)
        if side * side == n_tok:
            sim_tokens = similarity
        else:
            side2 = int((n_tok - 1) ** 0.5)
            if side2 * side2 == (n_tok - 1):
                sim_tokens = similarity[:, 1:, :]
            else:
                sim_tokens = similarity  # fallback

        similarity_map = get_similarity_map(sim_tokens, self.img_size).permute(0, 3, 1, 2)
        return text_probs, similarity_map


# -------------------------
# Visual adapter (same as AdaptCLIP, but CLS-safe)
# -------------------------
class VisualAdapter(nn.Module):
    def __init__(self, img_size, patch_size, input_dim=768, reduction=4, layers_num=1):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.input_dim = input_dim
        self.layers_num = layers_num
        self.reduction = reduction
        self.local_adater = ResMLP(input_dim, reduction=reduction)
        self.global_adapter = ResMLP(input_dim, reduction=reduction)

    def forward(self, image_features, patch_features, static_text_features):
        static_text_features = torch.stack(torch.chunk(static_text_features, dim=0, chunks=2), dim=1)
        static_text_features = static_text_features / static_text_features.norm(dim=-1, keepdim=True)

        image_feature = self.global_adapter(image_features)
        patch_feature = self.local_adater(patch_features[-1])

        image_feature = image_feature / image_feature.norm(dim=-1, keepdim=True)
        patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)

        static_text_probs = image_feature.unsqueeze(1) @ static_text_features.permute(0, 2, 1)
        static_text_probs = static_text_probs[:, 0, ...] / 0.07

        similarity, _ = compute_similarity(patch_feature, static_text_features[0])
        sim_tokens = strip_cls_if_present_tokens(similarity, self.img_size, self.patch_size)
        similarity_map = get_similarity_map(sim_tokens, self.img_size).permute(0, 3, 1, 2)

        return static_text_probs, similarity_map


# -------------------------
# PQ adapter (same as AdaptCLIP, but CLS-safe)
# -------------------------
class PQAdapter(nn.Module):
    """
    Ported from AdaptCLIP (PQAdapter) with CLS-safe handling for SigLIP tokens.

    forward(query_feats, query_patch_feats, prompt_feats, prompt_patch_feats) -> 
        global_logits(list of [B,2]), local_scores(list of [B,2,H,W]), align_scores(list of [B,1,H,W])
    """

    def __init__(self, img_size, patch_size, context=True, input_dim=768, mid_dim=128, layers_num=4):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.input_dim = input_dim
        self.layers_num = layers_num
        self.mid_dim = mid_dim
        self.context = context

        self.sharebn = nn.ModuleList([nn.BatchNorm2d(input_dim) for _ in range(layers_num)])

        # ===== local head: output 2 channels (normal/anomaly) =====
        local_adapter = nn.Sequential(
            nn.Conv2d(input_dim, mid_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(mid_dim, mid_dim, kernel_size=2, stride=2, padding=0),

            nn.Conv2d(mid_dim, mid_dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(mid_dim // 2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(mid_dim // 2, mid_dim // 2, kernel_size=2, stride=2, padding=0),

            nn.Conv2d(mid_dim // 2, 2, kernel_size=1, stride=1, padding=0)
        )

        # ===== global head: output 2 logits =====
        global_adapter = nn.Sequential(
            nn.Linear(input_dim, mid_dim, bias=False),
            nn.LayerNorm(mid_dim),        # ✅替换BN
            nn.ReLU(inplace=True),

            nn.Linear(mid_dim, mid_dim // 2, bias=False),
            nn.LayerNorm(mid_dim // 2),   # ✅替换BN
            nn.ReLU(inplace=True),

            nn.Linear(mid_dim // 2, 2, bias=False)
        )


        self.local_adapter = nn.ModuleList([local_adapter for _ in range(layers_num)])
        self.global_adapter = nn.ModuleList([global_adapter for _ in range(layers_num)])

    def _strip_cls_if_present_BLD(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        For SigLIP some variants may have L = (H/ps)*(W/ps) without CLS.
        For CLIP-like models, L = 1 + grid^2 with CLS at index 0.
        This function removes CLS only when needed.
        """
        B, L, D = x.shape
        grid = (self.img_size // self.patch_size) ** 2  # e.g. 24*24=576
        if L == grid + 1:
            return x[:, 1:, :]  # has CLS
        if L == grid:
            return x  # no CLS
        # fallback: if L-1 is perfect square and L isn't, treat first as CLS
        if (L - 1) > 0:
            s = int((L - 1) ** 0.5)
            if s * s == (L - 1):
                return x[:, 1:, :]
        return x

    def forward(self, query_feats, query_patch_feats, prompt_feats, prompt_patch_feats):
        """
        query_feats: [B, D] (not used directly, kept for interface consistency)
        query_patch_feats: list of [B, L, D] (one per selected layer)
        prompt_feats: [B, S, D]  (not used directly)
        prompt_patch_feats: list of [B, S, L, D]
        """
        global_logits, local_scores, align_scores = [], [], []

        # patch-level
        for lay_idx, query_patch_feat in enumerate(query_patch_feats):
            prompt_patch_feat = prompt_patch_feats[lay_idx]  # [B,S,L,D]

            # normalize
            query_patch_feat = F.normalize(query_patch_feat, dim=-1)       # [B,L,D]
            prompt_patch_feat = F.normalize(prompt_patch_feat, dim=-1)     # [B,S,L,D]

            b, dim = query_patch_feat.shape[0], query_patch_feat.shape[-1]

            # CLS-safe strip
            query_tok = self._strip_cls_if_present_BLD(query_patch_feat)          # [B,L',D]
            prompt_tok = self._strip_cls_if_present_BLD(prompt_patch_feat[:, 0])  # [B,L',D] (dummy for shape check)

            # apply same strip to prompt for all shots
            # (do it by checking original L)
            B, S, L, D = prompt_patch_feat.shape
            grid = (self.img_size // self.patch_size) ** 2
            if L == grid + 1:
                prompt_tok_all = prompt_patch_feat[:, :, 1:, :]  # [B,S,L',D]
            elif L == grid:
                prompt_tok_all = prompt_patch_feat               # [B,S,L',D]
            else:
                # fallback: assume first token is CLS if L-1 is square
                if (L - 1) > 0 and int((L - 1) ** 0.5) ** 2 == (L - 1):
                    prompt_tok_all = prompt_patch_feat[:, :, 1:, :]
                else:
                    prompt_tok_all = prompt_patch_feat

            # flatten shots: [B, S*L', D]
            prompt_tok_all = prompt_tok_all.reshape(b, -1, dim)  # [B, SL, D]

            # ===== alignment: for each query patch, find nearest prompt patch =====
            # distance = 1 - cos_sim
            # query_tok: [B, Lq, D], prompt_tok_all: [B, Lp, D]
            dist = 1.0 - torch.bmm(query_tok, prompt_tok_all.permute(0, 2, 1))  # [B, Lq, Lp]
            align_score, min_idx = torch.min(dist, dim=-1)                      # [B, Lq], [B, Lq]

            # align score map -> [B,1,h,w] then upsample to img
            side = self.img_size // self.patch_size
            if align_score.shape[1] != side * side:
                # last safety: if token count not square, crash with clear msg
                raise RuntimeError(
                    f"PQAdapter: token count {align_score.shape[1]} not square (expected {side*side}). "
                    f"Check image_size/patch_size or tokenization."
                )
            align_map = align_score.reshape(b, 1, side, side)
            align_map = F.interpolate(align_map, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            align_scores.append(align_map)

            # gather aligned prompt feats: [B, Lq, D]
            align_prompt_feat = prompt_tok_all[torch.arange(b, device=min_idx.device).unsqueeze(1), min_idx]

            # reshape to 2D feature maps
            q2d = query_tok.permute(0, 2, 1).reshape(b, dim, side, side)
            p2d = align_prompt_feat.permute(0, 2, 1).reshape(b, dim, side, side)

            # fusion
            if self.context:
                fusion = q2d + torch.abs(q2d - p2d)
            else:
                fusion = torch.abs(q2d - p2d)

            fusion = self.sharebn[lay_idx](fusion)

            # ===== local =====
            local_score = self.local_adapter[lay_idx](fusion)   # [B,2,H',W']
            local_score = local_score.softmax(dim=1)
            local_score = F.interpolate(local_score, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            local_scores.append(local_score)

            # ===== global =====
            fusion_img = fusion.view(b, dim, -1)  # [B,D,HW]
            fusion_img = (fusion_img.mean(dim=-1) + fusion_img.topk(10, dim=-1)[0].mean(dim=-1)) / 2.0  # [B,D]
            gl = self.global_adapter[lay_idx](fusion_img)  # [B,2]
            global_logits.append(gl)

        return global_logits, local_scores, align_scores
