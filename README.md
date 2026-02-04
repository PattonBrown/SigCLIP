# SigCLIP (Fixed) — AdaptCLIP with SigLIP / SigLIP2 backbones

This repository is a **working** port of the official **AdaptCLIP** codebase to **HuggingFace SigLIP / SigLIP2** backbones.

It follows AdaptCLIP’s training/testing protocol:
- Same `Dataset` / `PromptDataset` few-shot prompt sampling (k-shot normal prompts)
- Same three adapters: **TextualAdapter (TA)**, **VisualAdapter (VA)**, **Prompt-Query Adapter (PQA)**
- Same losses & metrics (image-level and pixel-level)

## What was fixed compared to the draft SigCLIP implementation

1) **Text encoder works**: robust tokenizer loading + correct `attention_mask`.
2) **Correct embedding space**: uses the *pretrained* `vision_projection` / `text_projection` (projection_dim), instead of random linear layers.
3) **Patch tokens projected** into the same space as text features so that similarity maps are meaningful.
4) **Training / testing scripts match AdaptCLIP** (prompt-query pipeline, three adapters, same args style).
5) **Transforms aligned to SigLIP** (default mean/std = 0.5).

## Supported backbones (all are HuggingFace model ids)

You can pass **any** HF model id via `--pretrained_model`. Common choices:
- SigLIP: `google/siglip-large-patch16-384`
- SigLIP2: `google/siglip2-large-patch16-384`
- Often used in FLUX pipelines: `google/siglip-so400m-patch14-384`

> If `--image_size` is omitted, we auto-use the model config’s image size.
> If `--features_list` is omitted, we auto-pick 4 evenly spaced transformer layers.

## Install

```bash
pip install -r requirements.txt
```

## Data preparation (few-shot prompts)

Generate `meta.json` like the original AdaptCLIP / AnomalyCLIP:

```bash
python dataset/mvtec.py   # for MVTec AD
python dataset/visa.py    # for VisA
```

## Train

Example: train on **MVTec** with SigLIP-Large (4-shot), enabling **TA + VA + PQA**:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py   --dataset mvtec   --train_data_path /path/to/mvtec   --save_path ./sigclip_checkpoints/mvtec_siglip_large   --pretrained_model google/siglip-large-patch16-384   --k_shots 4   --epoch 50   --learning_rate 1e-4   --batch_size 2   --visual_learner --textual_learner --pq_learner --pq_context
```

Swap backbones by only changing `--pretrained_model`:
- `google/siglip2-large-patch16-384`
- `google/siglip-so400m-patch14-384`

### DPAM note

`--dpam_layer` is kept for compatibility with AdaptCLIP scripts, but **DPAM is not implemented for SigLIP in this fixed port** (it is treated as a no-op). Keep it at `0`.

## Test

```bash
CUDA_VISIBLE_DEVICES=0 python test.py   --dataset mvtec   --test_data_path /path/to/mvtec   --save_path ./results/mvtec_siglip_large   --checkpoint_path ./sigclip_checkpoints/mvtec_siglip_large/epoch_50.pth   --pretrained_model google/siglip-large-patch16-384   --k_shots 4   --batch_size 2   --visual_learner --textual_learner --pq_learner --pq_context
```

## Scripts

- `scripts/train_sigclip.sh` / `scripts/test_sigclip.sh`: runnable templates
- `scripts/test_all_backbones.sh`: example loop over SigLIP / SigLIP2 / Flux-style SigLIP

## Acknowledgements

This repo is based on the official AdaptCLIP training/evaluation pipeline, with the CLIP backbone replaced by HuggingFace SigLIP/SigLIP2.
