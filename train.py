"""
Training script for SigCLIP (SigLIP/SigLIP2) anomaly detection adapters.

This file follows the original AdaptCLIP training protocol:
- Few-shot normal prompts (k-shot) via PromptDataset
- Three adapters: TextualAdapter / VisualAdapter / PQAdapter
- Same losses (global CE + local focal + dice)

Backbone is HuggingFace SigLIP / SigLIP2.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from einops import rearrange
from tqdm import tqdm

import sigcliplib
from sigcliplib import (
    BinaryDiceLoss,
    FocalLoss,
    PQAdapter,
    TextualAdapter,
    VisualAdapter,
    default_feature_layers,
)
from dataset import Dataset
from tools import get_logger, get_transform, setup_seed


def ddp_setup():
    """
    Setup DDP if launched via torchrun.
    Must be called BEFORE any CUDA tensor/model is created.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl", init_method="env://")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        # CRITICAL: bind this process to its GPU BEFORE any CUDA op
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        return True, device, local_rank, rank, world_size

    # single process
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return False, device, 0, 0, 1


def is_rank0(rank: int) -> bool:
    return rank == 0


def train(args):
    # ---------------- DDP setup (must be first) ----------------
    ddp, device, local_rank, rank, world_size = ddp_setup()

    dataset_name = args.dataset
    save_path = args.save_path
    batch_size = args.batch_size
    k_shots = args.k_shots
    seed = args.seed

    vl_reduction = args.vl_reduction
    pq_mid_dim = args.pq_mid_dim
    pq_context = args.pq_context

    # Only rank0 writes logs/checkpoints (avoid file corruption)
    if is_rank0(rank):
        os.makedirs(save_path, exist_ok=True)
        mode = "train"
        log_file = f"{dataset_name}_{seed}seed_{k_shots}shot_{mode}_log.txt"
        logger = get_logger(save_path, log_file)
        logger.info("\n")
        logger.info(args)
        logger.info(f"DDP={ddp}, world_size={world_size}, local_rank={local_rank}, device={device}")
    else:
        logger = None

    # ---------------- backbone ----------------
    # IMPORTANT: pass torch.device("cuda:local_rank") not "cuda"
    model, _ = sigcliplib.load(args.pretrained_model, device=device)

    # Use model default image size unless overridden
    img_size = model.info.image_size if args.image_size is None else int(args.image_size)

    # Choose default feature layers based on transformer depth if not provided
    if args.features_list is None or len(args.features_list) == 0:
        features_list = default_feature_layers(model.info.num_layers)
    else:
        features_list = [int(x) for x in args.features_list]

    DPAM_layer = int(getattr(args, "dpam_layer", 0))
    patch_size = model.info.patch_size
    input_dim = model.embed_dim
    # compatibility (no-op in this port)
    model.visual.DAPM_replace(DPAM_layer=DPAM_layer)

    if logger is not None:
        logger.info(f"Image size: {img_size}")
        logger.info(f"Features list: {features_list}")
        logger.info(f"DPAM layer: {DPAM_layer}")
        logger.info(f"Patch size: {patch_size}")
        logger.info(f"Input dim: {input_dim}")

    # ---------------- Init Adapters ----------------
    # NOTE: you previously moved model->cpu to build TextualAdapter to reduce VRAM spike.
    # In DDP, doing this is fine, but must move back to *this rank's device* afterwards.
    model_cpu = model.to("cpu")
    textual_learner = TextualAdapter(model_cpu, img_size, args.n_ctx)
    visual_learner = VisualAdapter(img_size, patch_size, input_dim=input_dim, reduction=vl_reduction)
    pq_learner = PQAdapter(
        img_size,
        patch_size,
        context=pq_context,
        input_dim=input_dim,
        mid_dim=pq_mid_dim,
        layers_num=len(features_list),
    )

    # Move everything to the correct GPU for this process
    model = model.to(device)
    textual_learner = textual_learner.to(device)
    visual_learner = visual_learner.to(device)
    pq_learner = pq_learner.to(device)

    model.eval()
    textual_learner.train()
    visual_learner.train()
    pq_learner.train()

    # Wrap learnable modules in DDP (backbone stays eval/frozen)
    if ddp:
        # find_unused_parameters=True is safer since you have conditional branches
        textual_learner = torch.nn.parallel.DistributedDataParallel(
            textual_learner, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )
        visual_learner = torch.nn.parallel.DistributedDataParallel(
            visual_learner, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )
        pq_learner = torch.nn.parallel.DistributedDataParallel(
            pq_learner, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True
        )

    # ---------------- Optimizer and Loss ----------------
    optimizer = torch.optim.Adam(
        list(textual_learner.parameters())
        + list(visual_learner.parameters())
        + list(pq_learner.parameters()),
        lr=args.learning_rate,
        betas=(0.5, 0.999),
    )
    loss_focal = FocalLoss()
    loss_dice = BinaryDiceLoss()

    # ---------------- Data ----------------
    preprocess, target_transform = get_transform(image_size=img_size)
    train_data = Dataset(
        root=args.train_data_path,
        transform=preprocess,
        target_transform=target_transform,
        dataset_name=dataset_name,
        k_shots=k_shots,
        save_dir=save_path,
        mode="train",
        seed=seed,
        
        query_split=args.train_split,        # 默认 train；你跑时传 --train_split test
        # ✅prompt 建议永远从 train 抽 normal
        prompt_split="train",
        prompt_mode="kshot",                 # 返回 [S,C,H,W]，匹配 train.py 的 b,s,c,h,w
        
    )

    if ddp:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_data, num_replicas=world_size, rank=rank, shuffle=True, seed=seed
        )
        shuffle = False
    else:
        train_sampler = None
        shuffle = True

    train_loader = torch.utils.data.DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True if ddp else False,  # DDP typically prefers drop_last to keep batches aligned
    )

    # ---------------- forward and backward ----------------
    # For DDP-wrapped textual_learner, access module via .module
    tl = textual_learner.module if ddp else textual_learner
    tl.prepare_static_text_feature(model)

    # tqdm only on rank0 (avoid messy logs)
    epoch_iter = range(args.epoch)
    if is_rank0(rank):
        epoch_iter = tqdm(epoch_iter, desc="epoch")

    for epoch in epoch_iter:
        if ddp:
            train_sampler.set_epoch(epoch)

        local_loss_list = []
        global_loss_list = []

        # Inner loop tqdm only on rank0
        iter_loader = train_loader
        if is_rank0(rank):
            iter_loader = tqdm(train_loader, desc="iter", leave=False)

        for items in iter_loader:
            prompt_image = items["prompt_img"].to(device, non_blocking=True)  # B*s*c*h*w
            b, s, c, h, w = prompt_image.shape
            prompt_image = prompt_image.reshape(-1, c, h, w)

            image = items["img"].to(device, non_blocking=True)
            label = items["anomaly"].to(device, non_blocking=True)

            gt = items["img_mask"].squeeze().to(device, non_blocking=True)
            gt = (gt > 0.5).float()

            with torch.no_grad():
                query_feats, query_patch_feats = model.encode_image(image, features_list, DPAM_layer=DPAM_layer)
                prompt_feats, prompt_patch_feats = model.encode_image(prompt_image, features_list, DPAM_layer=DPAM_layer)

                prompt_feats = prompt_feats.reshape(b, s, -1)
                for idx in range(len(features_list)):
                    prompt_patch_feats[idx] = rearrange(
                        prompt_patch_feats[idx], "(b s) l d -> b s l d", b=b, s=s
                    )

            local_loss = 0.0
            global_loss = 0.0

            # ====================== visual_adapter ======================
            if args.visual_learner:
                tl = textual_learner.module if ddp else textual_learner
                static_text_features = tl.static_text_features
                global_logit, local_score = (visual_learner(image_features=query_feats,
                                                           patch_features=query_patch_feats,
                                                           text_features=static_text_features)
                                             if False else visual_learner(query_feats, query_patch_feats, static_text_features))

                global_loss = global_loss + F.cross_entropy(global_logit, label.long())
                local_loss = local_loss + loss_focal(local_score, gt)
                local_loss = local_loss + loss_dice(local_score[:, 1, :, :], gt)
                local_loss = local_loss + loss_dice(local_score[:, 0, :, :], 1 - gt)

            # ====================== textual_adapter ======================
            if args.textual_learner:
                tl = textual_learner.module if ddp else textual_learner
                learned_prompts, tokenized_prompts = tl()
                learned_text_features = model.encode_text(learned_prompts, tokenized_prompts).float()
                global_logit, local_score = tl.compute_global_local_score(
                    query_feats, query_patch_feats, learned_text_features
                )

                global_loss = global_loss + F.cross_entropy(global_logit, label.long())
                local_loss = local_loss + loss_focal(local_score, gt)
                local_loss = local_loss + loss_dice(local_score[:, 1, :, :], gt)
                local_loss = local_loss + loss_dice(local_score[:, 0, :, :], 1 - gt)

            # ====================== pq_adapter ======================
            if args.pq_learner:
                global_logits, local_score_list, _align_score_list = (pq_learner(query_feats, query_patch_feats, prompt_feats, prompt_patch_feats))

                for gl in global_logits:
                    global_loss = global_loss + F.cross_entropy(gl, label.long())

                for ls in local_score_list:
                    local_loss = local_loss + loss_focal(ls, gt)
                    local_loss = local_loss + loss_dice(ls[:, 1, :, :], gt)
                    local_loss = local_loss + loss_dice(ls[:, 0, :, :], 1 - gt)

            optimizer.zero_grad(set_to_none=True)
            (local_loss + global_loss).backward()
            optimizer.step()

            # Only record on rank0 (optional); otherwise you can all_reduce means if you want exact global mean
            if is_rank0(rank):
                global_loss_list.append(float(global_loss.detach().cpu()))
                local_loss_list.append(float(local_loss.detach().cpu()))

        if is_rank0(rank) and ((epoch + 1) % args.print_freq == 0):
            logger.info(
                f"epoch [{epoch+1}/{args.epoch}], "
                f"global_loss:{np.mean(global_loss_list):.4f}, local_loss:{np.mean(local_loss_list):.4f}"
            )

        if is_rank0(rank) and ((epoch + 1) % args.save_freq == 0):
            ckp_path = os.path.join(save_path, f"epoch_{epoch+1}.pth")
            # unwrap ddp modules before saving
            tl = textual_learner.module if ddp else textual_learner
            vl = visual_learner.module if ddp else visual_learner
            pq = pq_learner.module if ddp else pq_learner
            torch.save(
                {
                    "textual_learner": tl.state_dict(),
                    "visual_learner": vl.state_dict(),
                    "pq_learner": pq.state_dict(),
                    "args": vars(args),
                    "features_list": features_list,
                    "img_size": img_size,
                },
                ckp_path,
            )

    # Cleanup
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("SigCLIP (HF SigLIP/SigLIP2)", add_help=True)
    parser.add_argument("--train_data_path", type=str, required=True, help="train dataset root (e.g., mvtec root)")
    parser.add_argument("--save_path", type=str, default="./sigclip_checkpoints", help="path to save checkpoints/logs")
    parser.add_argument("--dataset", type=str, default="mvtec", help="dataset name: mvtec / visa / ...")
    parser.add_argument("--pretrained_model", type=str, default="google/siglip-large-patch16-384", help="HF model id")
    parser.add_argument("--n_ctx", type=int, default=12, help="textual prompt length")
    parser.add_argument(
        "--features_list",
        type=int,
        nargs="+",
        default=None,
        help="feature layers (1..num_layers). If omitted, choose 4 layers automatically.",
    )
    parser.add_argument("--dpam_layer", type=int, default=0, help="compat flag; no-op in this port (keep 0)")
    parser.add_argument("--epoch", type=int, default=50, help="epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=2, help="batch size per GPU")
    parser.add_argument("--image_size", type=int, default=None, help="override image size; default uses model config")
    parser.add_argument("--print_freq", type=int, default=1, help="print frequency")
    parser.add_argument("--save_freq", type=int, default=1, help="save frequency")
    parser.add_argument("--seed", type=int, default=10, help="random seed")
    parser.add_argument("--k_shots", type=int, default=4, help="how many normal prompt samples per class")
    parser.add_argument("--num_workers", type=int, default=4, help="dataloader workers")

    parser.add_argument("--visual_learner", action="store_true", help="enable visual adapter")
    parser.add_argument("--textual_learner", action="store_true", help="enable textual adapter")
    parser.add_argument("--pq_learner", action="store_true", help="enable prompt-query adapter")
    parser.add_argument("--vl_reduction", type=int, default=4, help="visual adapter reduction")
    parser.add_argument("--pq_mid_dim", type=int, default=128, help="PQ adapter mid dim")
    parser.add_argument("--pq_context", action="store_true", help="enable context feature for PQ")
    parser.add_argument("--train_split", type=str, default="train", choices=["train","test"])


    args = parser.parse_args()

    # IMPORTANT: for DDP, all ranks should use same seed base; sampler uses it too
    setup_seed(args.seed)

    train(args)
