"""
Backbone wrappers for HuggingFace SigLIP / SigLIP2.

Goal: match AdaptCLIP's CLIP interface:
- encode_image(images, features_list, DPAM_layer, ffn) -> (global_feat, [patch_feats per layer])
- encode_text(input_ids) -> text_feat
- encode_text_learn(inputs_embeds, tokenized_prompts) -> text_feat

Notes
- We project ALL vision tokens (CLS + patches) using the *pretrained* vision_projection so that
  patch tokens live in the same embedding space as text features.
- DPAM is kept as a no-op here (for compatibility with AdaptCLIP scripts).
- Some transformers builds may not return out.hidden_states for SigLIP vision even when requested.
  We provide a robust fallback using forward hooks to capture intermediate block outputs.
- IMPORTANT (Text): In some transformers versions, SiglipTextModel does NOT accept inputs_embeds.
  It requires input_ids. For learnable prompts, we therefore pass input_ids and override token
  embeddings before the encoder (prompt tuning style).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union, Dict, Any

import torch
import torch.nn as nn


@dataclass
class SigLIPBackboneInfo:
    model_id: str
    image_size: int
    patch_size: int
    num_layers: int
    hidden_size: int
    projection_dim: int
    text_hidden_size: int
    max_text_len: int


class _VisualProxy:
    """Expose AdaptCLIP-like attributes/methods via model.visual.*"""

    def __init__(self, parent: "SigLIPBackbone"):
        self._p = parent

    @property
    def patch_size(self) -> int:
        return self._p.info.patch_size

    def DAPM_replace(self, DPAM_layer: Optional[int] = None):
        self._p.dpam_layer = DPAM_layer or 0


class SigLIPBackbone(nn.Module):
    def __init__(self, hf_model: nn.Module, tokenizer, info: SigLIPBackboneInfo):
        super().__init__()
        self.hf_model = hf_model
        self.tokenizer = tokenizer
        self.info = info

        # Try to force config flags (some versions rely on config)
        for obj in [
            getattr(self.hf_model, "config", None),
            getattr(getattr(self.hf_model, "vision_model", None) or getattr(self.hf_model, "vision", None), "config", None),
            getattr(getattr(self.hf_model, "text_model", None) or getattr(self.hf_model, "text", None), "config", None),
        ]:
            try:
                if obj is not None:
                    obj.output_hidden_states = True
                    obj.return_dict = True
            except Exception:
                pass

        # Use pretrained projections if available
        self.vision_projection = getattr(hf_model, "vision_projection", None)
        self.text_projection = getattr(hf_model, "text_projection", None)

        if self.vision_projection is None:
            self.vision_projection = nn.Linear(info.hidden_size, info.projection_dim, bias=False)
        if self.text_projection is None:
            self.text_projection = nn.Linear(info.text_hidden_size, info.projection_dim, bias=False)

        self.visual = _VisualProxy(self)
        self.dpam_layer = 0

    @property
    def embed_dim(self) -> int:
        return self.info.projection_dim

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    # ---------------- Vision helpers ----------------

    def _get_vision_module(self):
        vision = getattr(self.hf_model, "vision_model", None) or getattr(self.hf_model, "vision", None)
        if vision is None:
            raise RuntimeError("hf_model has no vision_model/vision attribute")
        return vision

    def _call_vision(self, pixel_values: torch.Tensor, output_hidden_states: bool = False, return_dict: bool = True):
        # IMPORTANT: call vision submodule directly, not get_image_features()
        vision = self._get_vision_module()
        return vision(
            pixel_values=pixel_values,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

    def _get_vision_layers(self):
        vision = self._get_vision_module()
        candidates = [
            ("encoder", "layers"),
            ("encoder", "layer"),
            ("layers",),
            ("blocks",),
            ("transformer", "layers"),
            ("transformer", "blocks"),
        ]
        for path in candidates:
            cur = vision
            ok = True
            for p in path:
                if not hasattr(cur, p):
                    ok = False
                    break
                cur = getattr(cur, p)
            if not ok:
                continue
            if isinstance(cur, nn.ModuleList):
                return list(cur)
            if isinstance(cur, (list, tuple)) and len(cur) > 0:
                return list(cur)
        return None

    def _vision_forward_with_hooks(self, image: torch.Tensor, need_layers_1based: List[int]) -> Dict[int, torch.Tensor]:
        layers = self._get_vision_layers()
        if layers is None:
            raise RuntimeError("Cannot locate SigLIP vision transformer layers for hook fallback.")

        captured: Dict[int, torch.Tensor] = {}
        hooks = []

        def make_hook(li_1based: int):
            def _hook(module, inp, out):
                captured[li_1based] = out
            return _hook

        for li in need_layers_1based:
            li0 = li - 1
            if 0 <= li0 < len(layers):
                hooks.append(layers[li0].register_forward_hook(make_hook(li)))

        try:
            _ = self._call_vision(image, output_hidden_states=False, return_dict=True)
        finally:
            for h in hooks:
                try:
                    h.remove()
                except Exception:
                    pass

        return captured

    # ---------------- Text helpers ----------------

    def _get_text_module(self):
        text = getattr(self.hf_model, "text_model", None) or getattr(self.hf_model, "text", None)
        if text is None:
            raise AttributeError("HF model has no text_model/text attribute.")
        return text

    def _get_text_embeddings(self):
        text = self._get_text_module()
        # SiglipTextModel typically exposes get_input_embeddings()
        emb = text.get_input_embeddings()
        return emb

    def _get_text_position_embeddings(self):
        text = self._get_text_module()
        # Common paths for position embeddings in HF
        if hasattr(text, "embeddings"):
            emb = text.embeddings
            if hasattr(emb, "position_embedding"):
                return emb.position_embedding
            if hasattr(emb, "position_embeddings"):
                return emb.position_embeddings
        # fallback: no explicit position embeddings found
        return None

    def _get_text_encoder(self):
        text = self._get_text_module()
        # Common paths
        if hasattr(text, "encoder"):
            return text.encoder
        if hasattr(text, "transformer"):
            return text.transformer
        raise AttributeError("Cannot locate text encoder (encoder/transformer) in SigLIP text module.")

    def _get_text_final_layernorm(self):
        text = self._get_text_module()
        # Common names
        for name in ["final_layer_norm", "post_layernorm", "layernorm", "ln_final"]:
            if hasattr(text, name):
                return getattr(text, name)
        # sometimes under embeddings
        if hasattr(text, "embeddings") and hasattr(text.embeddings, "layer_norm"):
            return text.embeddings.layer_norm
        return None

    def _get_text_dropout(self):
        text = self._get_text_module()
        if hasattr(text, "embeddings") and hasattr(text.embeddings, "dropout"):
            return text.embeddings.dropout
        if hasattr(text, "dropout"):
            return text.dropout
        return None

    def _get_text_pooler(self):
        text = self._get_text_module()
        # SigLIP often has pooler
        if hasattr(text, "pooler"):
            return text.pooler
        return None

    def _build_extended_attention_mask(self, attention_mask: torch.Tensor, dtype: torch.dtype):
        """
        Many HF encoders expect attention mask in shape [B, 1, 1, L] with 0 for keep, -inf for masked.
        We'll build a safe generic version.
        """
        # attention_mask: [B, L] with 1 for valid, 0 for pad
        if attention_mask.dim() != 2:
            raise ValueError(f"attention_mask must be [B,L], got {tuple(attention_mask.shape)}")
        # convert to [B, 1, 1, L]
        extended = attention_mask[:, None, None, :].to(dtype=dtype)
        # masked positions -> large negative
        extended = (1.0 - extended) * torch.finfo(dtype).min
        return extended

    def _forward_text_with_override_embeds(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        override_inputs_embeds: torch.Tensor,
    ):
        """
        Manual text forward that satisfies SiglipTextModel's requirement for input_ids,
        while overriding token embeddings before encoder. This avoids relying on
        inputs_embeds support in transformers.
        """
        text = self._get_text_module()
        embed_layer = self._get_text_embeddings()
        pos_emb = self._get_text_position_embeddings()
        encoder = self._get_text_encoder()
        ln = self._get_text_final_layernorm()
        dropout = self._get_text_dropout()
        pooler = self._get_text_pooler()

        # Sanity shapes
        # input_ids: [B, L]
        # override_inputs_embeds: [B, L, D]
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [B,L], got {tuple(input_ids.shape)}")
        if override_inputs_embeds.dim() != 3:
            raise ValueError(f"override_inputs_embeds must be [B,L,D], got {tuple(override_inputs_embeds.shape)}")
        if override_inputs_embeds.shape[:2] != input_ids.shape:
            raise ValueError(
                f"override_inputs_embeds shape {tuple(override_inputs_embeds.shape)} "
                f"must match input_ids shape {tuple(input_ids.shape)} in first two dims"
            )

        hidden_states = override_inputs_embeds

        # Add position embeddings if available
        if pos_emb is not None:
            bsz, seq_len = input_ids.shape
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, seq_len)
            pos = pos_emb(position_ids)
            hidden_states = hidden_states + pos

        if ln is not None:
            hidden_states = ln(hidden_states)
        if dropout is not None:
            hidden_states = dropout(hidden_states)

        # Build extended attention mask (encoder usually expects it)
        dtype = hidden_states.dtype
        ext_mask = self._build_extended_attention_mask(attention_mask, dtype=dtype)

        # Encoder call: be robust to signature differences
        enc_out = None
        try:
            enc_out = encoder(hidden_states=hidden_states, attention_mask=ext_mask, return_dict=True)
        except TypeError:
            try:
                enc_out = encoder(hidden_states, attention_mask=ext_mask, return_dict=True)
            except TypeError:
                # Some encoders want attention_mask as [B,L]
                enc_out = encoder(hidden_states, attention_mask=attention_mask, return_dict=True)

        last_hidden_state = getattr(enc_out, "last_hidden_state", None)
        if last_hidden_state is None:
            # some return tuple
            if isinstance(enc_out, (tuple, list)) and len(enc_out) > 0:
                last_hidden_state = enc_out[0]
            else:
                raise RuntimeError("Cannot retrieve last_hidden_state from text encoder output.")

        # Pooler output
        pooled = None
        if pooler is not None:
            try:
                pooled = pooler(last_hidden_state)
            except Exception:
                pooled = None
        if pooled is None:
            pooled = last_hidden_state[:, 0, :]

        # Return a minimal object with last_hidden_state/pooler_output fields
        class _Out:
            pass

        o = _Out()
        o.last_hidden_state = last_hidden_state
        o.pooler_output = pooled
        return o

    def _call_text(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds_override: Optional[torch.Tensor] = None,
    ):
        """
        Standard path: call SiglipTextModel with input_ids.
        Learnable prompt path: provide input_ids + attention_mask + inputs_embeds_override,
        then run manual forward to override embeddings.
        """
        if attention_mask is None and input_ids is not None:
            pad_id = self.tokenizer.pad_token_id if getattr(self.tokenizer, "pad_token_id", None) is not None else 0
            attention_mask = (input_ids != pad_id).long()

        if inputs_embeds_override is None:
            # plain text
            text = self._get_text_module()
            return text(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)

        # learnable prompt: manual forward w/ override embeddings
        return self._forward_text_with_override_embeds(
            input_ids=input_ids,
            attention_mask=attention_mask,
            override_inputs_embeds=inputs_embeds_override,
        )

    # ---------------- Public API ----------------

    def encode_image(
        self,
        image: torch.Tensor,
        features_list: Optional[List[int]] = None,
        DPAM_layer: Optional[int] = None,
        ffn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        _ = ffn
        _ = DPAM_layer

        if features_list is None:
            out = self._call_vision(image, output_hidden_states=False, return_dict=True)
            pooled = getattr(out, "pooler_output", None)
            if pooled is None:
                pooled = out.last_hidden_state[:, 0, :]
            global_feat = self.vision_projection(pooled)
            return global_feat

        out = self._call_vision(image, output_hidden_states=True, return_dict=True)
        hidden_states = getattr(out, "hidden_states", None)

        if hidden_states is None:
            need_layers = sorted(set(int(x) for x in features_list if int(x) > 0))
            captured = self._vision_forward_with_hooks(image, need_layers)
            if len(captured) == 0:
                raise RuntimeError("Vision hidden_states is None and hook fallback captured nothing.")
            max_layer = max(captured.keys())
            hidden_states = [None] * (max_layer + 1)
            for k, v in captured.items():
                hidden_states[k] = v
            out2 = self._call_vision(image, output_hidden_states=False, return_dict=True)
            last = out2.last_hidden_state
            pooled = getattr(out2, "pooler_output", None)
            if pooled is None:
                pooled = last[:, 0, :]
        else:
            last = out.last_hidden_state
            pooled = getattr(out, "pooler_output", None)
            if pooled is None:
                pooled = last[:, 0, :]

        global_feat = self.vision_projection(pooled)

        patch_tokens: List[torch.Tensor] = []
        for li in features_list:
            li_int = int(li)
            if li_int < 0:
                raise ValueError(f"Invalid features_list index: {li_int}")
            if li_int == 0:
                hs = hidden_states[0] if (hidden_states is not None and len(hidden_states) > 0) else last
            else:
                if hidden_states is None:
                    hs = last
                else:
                    li_clamped = min(li_int, len(hidden_states) - 1)
                    hs = hidden_states[li_clamped]
                    if hs is None:
                        hs = last
            patch_tokens.append(self.vision_projection(hs))

        return global_feat, patch_tokens

    def encode_text(self, text, tokenized_prompts: Optional[torch.Tensor] = None):
        """
        If tokenized_prompts is provided, `text` is assumed to be learnable prompt embeddings
        with shape [B(=2), L, D]. We MUST still pass input_ids to satisfy SiglipTextModel, and
        override embeddings before encoder.
        """
        pad_id = self.tokenizer.pad_token_id if getattr(self.tokenizer, "pad_token_id", None) is not None else 0

        if tokenized_prompts is None:
            input_ids = text
            attention_mask = (input_ids != pad_id).long()
            out = self._call_text(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds_override=None)
        else:
            # learnable prompts
            inputs_embeds = text  # [B, L, D]
            input_ids = tokenized_prompts  # [B, L]
            attention_mask = (input_ids != pad_id).long()

            out = self._call_text(
                input_ids=input_ids,
                attention_mask=attention_mask,
                inputs_embeds_override=inputs_embeds,
            )

        pooled = getattr(out, "pooler_output", None)
        if pooled is None:
            pooled = out.last_hidden_state[:, 0, :]
        return self.text_projection(pooled)

    def encode_text_learn(self, prompts, tokenized_prompts, deep_compound_prompts_text=None, normalize: bool = False):
        _ = deep_compound_prompts_text
        feats = self.encode_text(prompts, tokenized_prompts=tokenized_prompts)
        if normalize:
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def forward(self, image: torch.Tensor, text: torch.Tensor):
        img = self.encode_image(image)
        txt = self.encode_text(text)
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)

        logit_scale = getattr(self.hf_model, "logit_scale", None)
        if logit_scale is None:
            scale = torch.tensor(10.0, device=img.device, dtype=img.dtype)
        else:
            scale = logit_scale.exp()

        logits = scale * img @ txt.t()
        return logits, logits.t()
