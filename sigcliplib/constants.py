"""Constants for SigCLIP (SigLIP / SigLIP2) anomaly detection.

This repo is a drop-in SigLIP/SigLIP2 backbone for AdaptCLIP-style adapters (Textual/Visual/PQ).
"""

# SigLIP normalization parameters (most SigLIP checkpoints use [-1,1] style normalization)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

# OpenAI CLIP normalization parameters (kept for convenience)
OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)

# Default feature layers for common transformer depths (1-based, matching HF hidden_states indexing)
DEFAULT_FEATURE_LAYERS = {
    12: [3, 6, 9, 12],
    24: [6, 12, 18, 24],
    26: [6, 13, 20, 26],
    32: [8, 16, 24, 32],
}

# Recommended model ids to try (you can pass any HF model id)
RECOMMENDED_MODELS = [
    # SigLIP
    "google/siglip-base-patch16-224",
    "google/siglip-base-patch16-384",
    "google/siglip-large-patch16-256",
    "google/siglip-large-patch16-384",
    # SigLIP2 (if your transformers version supports it)
    "google/siglip2-base-patch16-224",
    "google/siglip2-large-patch16-384",
    # Often used as the SigLIP text-image encoder in FLUX pipelines
    "google/siglip-so400m-patch14-384",
]
