#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Eval script (Aligned with repo test.py) for SigCLIP (SigLIP/SigLIP2) anomaly detection adapters.

Key points (same as test.py):
- Build prompt memory from PromptDataset (k-shot normal)
- For each test sample, associate prompt feats by cls_name (+ view_id)
- Run Visual/Textual/PQ adapters
- Fuse pixel maps + align score (harmonic mean), apply gaussian smoothing
- Fuse image scores with anomaly_map_max (harmonic mean)
- Use tools.Evaluator to compute metrics (I-AUROC, P-AUROC, AUPRO, etc.)

This is the "correct" evaluation protocol for your repo.
"""

import argparse
import os
from tabulate import tabulate

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

import sigcliplib
from sigcliplib import (
    PQAdapter,
    TextualAdapter,
    VisualAdapter,
    fusion_fun,
    default_feature_layers,
)
from dataset import Dataset, PromptDataset
from tools import Evaluator, get_logger, get_transform, setup_seed


def prompt_association(image_memory, patch_memory, target_class_name):
    patch_level_num = len(patch_memory[target_class_name[0]])
    retrive_image = []
    retrive_patch = [[] for _ in range(patch_level_num)]

    for class_name in target_class_name:
        retrive_image.append(image_memory[class_name])  # S*D
        for l in range(patch_level_num):
            retrive_patch[l].append(patch_memory[class_name][l])

    retrive_image = torch.stack(retrive_image)  # B*S*D
    for l in range(patch_level_num):
        retrive_patch[l] = torch.stack(retrive_patch[l])  # B*S*L*D
    return retrive_image, retrive_patch


@torch.no_grad()
def build_prompt_memory(model, prompt_dataloader, device, obj_list, view_list, features_list, DPAM_layer):
    feats_scale_num = len(features_list)
    prompt_image_memory = {}
    prompt_patch_memory = {}

    image_temp = []
    patch_temp = [[] for _ in range(feats_scale_num)]
    cls_names_temp = []
    view_ids_temp = []

    for items in tqdm(prompt_dataloader, desc="build_prompt_memory"):
        cls_name = items["cls_name"]
        prompt_image = items["img"].to(device)
        view_id = items["view_id"]

        image_feat, patch_feat = model.encode_image(prompt_image, features_list, DPAM_layer=DPAM_layer)

        cls_names_temp.extend(cls_name)
        view_ids_temp.extend(view_id)
        image_temp.append(image_feat)
        for i in range(feats_scale_num):
            patch_temp[i].append(patch_feat[i])

    image_temp = torch.cat(image_temp, dim=0)
    for i in range(feats_scale_num):
        patch_temp[i] = torch.cat(patch_temp[i], dim=0)

    for obj in obj_list:
        if len(view_list) > 1:
            for vid in view_list:
                indice = (np.array(cls_names_temp) == obj) & (np.array(view_ids_temp) == vid)
                obj_name = obj + "_" + vid
                prompt_image_memory[obj_name] = image_temp[indice]
                prompt_patch_memory[obj_name] = []
                for i in range(feats_scale_num):
                    prompt_patch_memory[obj_name].append(patch_temp[i][[indice]])
        else:
            indice = (np.array(cls_names_temp) == obj)
            obj_name = obj
            prompt_image_memory[obj_name] = image_temp[indice]
            prompt_patch_memory[obj_name] = []
            for i in range(feats_scale_num):
                prompt_patch_memory[obj_name].append(patch_temp[i][[indice]])

    return prompt_image_memory, prompt_patch_memory


def main():
    parser = argparse.ArgumentParser("SigCLIP Eval (Aligned)", add_help=True)

    # paths
    parser.add_argument("--test_data_path", type=str, required=True, help="dataset root (e.g., mvtec root)")
    parser.add_argument("--save_path", type=str, required=True, help="path to save logs/results")
    parser.add_argument("--pretrained_model", type=str, default="google/siglip-large-patch16-384")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="path to epoch_XX.pth")

    # model/dataset
    parser.add_argument("--dataset", type=str, default="mvtec")
    parser.add_argument("--features_list", type=int, nargs="+", default=None)
    parser.add_argument("--dpam_layer", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--k_shots", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)

    # adapters
    parser.add_argument("--visual_learner", action="store_true")
    parser.add_argument("--textual_learner", action="store_true")
    parser.add_argument("--pq_learner", action="store_true")
    parser.add_argument("--vl_reduction", type=int, default=4)
    parser.add_argument("--pq_mid_dim", type=int, default=128)
    parser.add_argument("--pq_context", action="store_true")

    # eval & fusion
    parser.add_argument(
        "--eval_metrics",
        type=str,
        nargs="+",
        default=["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "P-AUPRO"],
    )
    parser.add_argument("--fusion_type", type=str, default="average_mean")
    parser.add_argument("--sigma", type=int, default=4)
    parser.add_argument("--class_name", type=str, default=None, help="only for special datasets")

    args = parser.parse_args()
    setup_seed(args.seed)
    os.makedirs(args.save_path, exist_ok=True)

    mode = "test"
    log_file = f"{args.dataset}_{args.seed}seed_{args.k_shots}shot_{mode}_log.txt"
    logger = get_logger(args.save_path, log_file)
    logger.info(args)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ====================== backbone ======================
    model, _ = sigcliplib.load(args.pretrained_model, device=device)
    img_size = model.info.image_size if args.image_size is None else int(args.image_size)

    if args.features_list is None or len(args.features_list) == 0:
        features_list = default_feature_layers(model.info.num_layers)
    else:
        features_list = [int(x) for x in args.features_list]

    DPAM_layer = int(args.dpam_layer)
    patch_size = model.info.patch_size
    input_dim = model.embed_dim
    model.visual.DAPM_replace(DPAM_layer=DPAM_layer)

    logger.info(f"Image size: {img_size}")
    logger.info(f"Features list: {features_list}")
    logger.info(f"DPAM layer: {DPAM_layer}")
    logger.info(f"Patch size: {patch_size}")
    logger.info(f"Input dim: {input_dim}")

    preprocess, target_transform = get_transform(image_size=img_size)

    # dataset
    if args.dataset in ["Real-IAD-Variety", "RealIAD"]:
        sample_level = True
        prompt_data = PromptDataset(
            root=args.test_data_path,
            transform=preprocess,
            target_transform=target_transform,
            dataset_name=args.dataset,
            k_shots=args.k_shots,
            save_dir=args.save_path,
            mode=mode,
            seed=args.seed,
            class_name=args.class_name,
        )
        test_data = Dataset(
            root=args.test_data_path,
            transform=preprocess,
            target_transform=target_transform,
            dataset_name=args.dataset,
            k_shots=args.k_shots,
            save_dir=args.save_path,
            mode=mode,
            seed=args.seed,
            class_name=args.class_name,
        )
    else:
        sample_level = False
        prompt_data = PromptDataset(
            root=args.test_data_path,
            transform=preprocess,
            target_transform=target_transform,
            dataset_name=args.dataset,
            k_shots=args.k_shots,
            save_dir=args.save_path,
            mode=mode,
            seed=args.seed,
        )
        test_data = Dataset(
            root=args.test_data_path,
            transform=preprocess,
            target_transform=target_transform,
            dataset_name=args.dataset,
            k_shots=args.k_shots,
            save_dir=args.save_path,
            mode=mode,
            seed=args.seed,
        )

    prompt_loader = torch.utils.data.DataLoader(prompt_data, batch_size=args.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    obj_list = test_data.obj_list
    view_list = test_data.view_list

    # ====================== adapters ======================
    textual_learner = TextualAdapter(model.to("cpu"), img_size, args.n_ctx)
    visual_learner = VisualAdapter(img_size, patch_size, input_dim=input_dim, reduction=args.vl_reduction)
    pq_learner = PQAdapter(
        img_size,
        patch_size,
        context=args.pq_context,
        input_dim=input_dim,
        mid_dim=args.pq_mid_dim,
        layers_num=len(features_list),
    )

    logger.info("\n" + "loading model from: " + args.checkpoint_path)
    ckpt = torch.load(args.checkpoint_path, map_location="cpu")
    textual_learner.load_state_dict(ckpt["textual_learner"])
    visual_learner.load_state_dict(ckpt["visual_learner"])
    pq_learner.load_state_dict(ckpt["pq_learner"])

    model.to(device)
    textual_learner.to(device)
    visual_learner.to(device)
    pq_learner.to(device)

    model.eval()
    textual_learner.eval()
    visual_learner.eval()
    pq_learner.eval()

    # evaluator
    cpu_eva = True
    evaluator = Evaluator("cpu" if cpu_eva else device, metrics=args.eval_metrics, sample_level=sample_level)

    # text features
    textual_learner.prepare_static_text_feature(model)
    static_text_features = textual_learner.static_text_features

    learned_prompts, tokenized_prompts = textual_learner()
    learned_text_features = model.encode_text_learn(learned_prompts, tokenized_prompts).float()

    # prompt memory
    if args.k_shots > 0:
        prompt_image_memory, prompt_patch_memory = build_prompt_memory(
            model, prompt_loader, device, obj_list, view_list, features_list, DPAM_layer
        )

    # ====================== inference loop ======================
    sample_ids, gt_masks, pr_masks = [], [], []
    cls_names, gt_anomalys, pr_anomalys, query_paths = [], [], [], []

    for items in tqdm(test_loader, desc="eval"):
        query_image = items["img"].to(device)
        B = query_image.shape[0]

        query_path = items["img_path"]
        cls_name = items["cls_name"]
        sample_id = items["sample_id"]

        gt_anomaly = items["anomaly"].to(device)
        gt_mask = items["img_mask"][:, 0]
        gt_mask = (gt_mask > 0.5).int().to(device)

        with torch.no_grad():
            query_feats, query_patch_feats = model.encode_image(query_image, features_list, DPAM_layer=DPAM_layer)

        # gather prompts for this batch
        if args.k_shots > 0:
            if len(view_list) > 1:
                target_cls = [cn + "_" + vid for cn, vid in zip(cls_name, items["view_id"])]
            else:
                target_cls = cls_name
            prompt_feats, prompt_patch_feats = prompt_association(prompt_image_memory, prompt_patch_memory, target_cls)

        # ---------------- visual ----------------
        if args.visual_learner:
            gl_vl, lm_vl = visual_learner(query_feats, query_patch_feats, static_text_features)
            local_vl_map = lm_vl[:, 1].detach()
            global_vl_score = gl_vl.softmax(-1)[:, 1].detach()

        # ---------------- textual ----------------
        if args.textual_learner:
            gl_tl, lm_tl = textual_learner.compute_global_local_score(query_feats, query_patch_feats, learned_text_features)
            local_tl_map = lm_tl[:, 1].detach()
            global_tl_score = gl_tl.softmax(-1)[:, 1].detach()

        # ---------------- PQ ----------------
        if args.pq_learner and args.k_shots > 0:
            gl_pq, local_pq_list, align_score_list = pq_learner(query_feats, query_patch_feats, prompt_feats, prompt_patch_feats)
            local_pq_list = [x[:, 1].unsqueeze(1) for x in local_pq_list]
            local_pq_map = torch.concat(local_pq_list, dim=1).mean(dim=1).detach()
            align_score = fusion_fun(align_score_list, fusion_type="harmonic_mean")[:, 0]

            if isinstance(gl_pq, list):
                global_pq_score = [x.softmax(-1).unsqueeze(-1) for x in gl_pq]
                global_pq_score = torch.concat(global_pq_score, dim=-1).mean(dim=-1).detach()
                global_pq_score = global_pq_score[:, 1].detach()
            else:
                global_pq_score = gl_pq.softmax(-1)[:, 1].detach()

        # ---------------- fuse ----------------
        if args.k_shots > 0:
            # pixel
            pixel_anomaly_map = fusion_fun([local_vl_map, local_tl_map, local_pq_map], fusion_type=args.fusion_type)
            pixel_anomaly_map = fusion_fun([pixel_anomaly_map, align_score], fusion_type="harmonic_mean")
            pixel_anomaly_map = torch.stack(
                [torch.from_numpy(gaussian_filter(i, sigma=args.sigma)) for i in pixel_anomaly_map.cpu()],
                dim=0,
            ).to(device)

            # image
            anomaly_map_max, _ = torch.max(pixel_anomaly_map.view(B, -1), dim=1)
            image_anomaly_pred = fusion_fun([global_vl_score, global_tl_score, global_pq_score], fusion_type=args.fusion_type)
            image_anomaly_pred = fusion_fun([image_anomaly_pred, anomaly_map_max], fusion_type="harmonic_mean")
        else:
            # pixel
            pixel_anomaly_map = fusion_fun([local_vl_map, local_tl_map], fusion_type=args.fusion_type)
            pixel_anomaly_map = torch.stack(
                [torch.from_numpy(gaussian_filter(i, sigma=args.sigma)) for i in pixel_anomaly_map.cpu()],
                dim=0,
            ).to(device)

            # image
            anomaly_map_max, _ = torch.max(pixel_anomaly_map.view(B, -1), dim=1)
            image_anomaly_pred = fusion_fun([global_vl_score, global_tl_score, anomaly_map_max], fusion_type=args.fusion_type)

        pixel_anomaly_map = torch.nan_to_num(pixel_anomaly_map, nan=0.0, posinf=0.0, neginf=0.0)
        image_anomaly_pred = torch.nan_to_num(image_anomaly_pred, nan=0.0, posinf=0.0, neginf=0.0)

        # collect
        sample_ids.append(np.array(sample_id))
        cls_names.append(np.array(cls_name))
        query_paths.append(np.array(query_path))

        if cpu_eva:
            gt_masks.append(gt_mask.int().cpu())
            pr_masks.append(pixel_anomaly_map.cpu())
            gt_anomalys.append(gt_anomaly.int().cpu())
            pr_anomalys.append(image_anomaly_pred.cpu())
        else:
            gt_masks.append(gt_mask.int())
            pr_masks.append(pixel_anomaly_map)
            gt_anomalys.append(gt_anomaly.int())
            pr_anomalys.append(image_anomaly_pred)

    # ====================== evaluation ======================
    results_eval = dict(
        sample_ids=sample_ids,
        gt_masks=gt_masks,
        pr_masks=pr_masks,
        cls_names=cls_names,
        gt_anomalys=gt_anomalys,
        pr_anomalys=pr_anomalys,
        query_paths=query_paths,
    )
    results_eval = {
        k: np.concatenate(v, axis=0) if k in ["cls_names", "query_paths", "sample_ids"] else torch.cat(v, dim=0)
        for k, v in results_eval.items()
    }

    msg = {}
    for idx, cn in enumerate(tqdm(obj_list, desc="metric_per_class")):
        metric_results = evaluator.run(results_eval, cn, logger)
        msg["Name"] = msg.get("Name", [])
        msg["Name"].append(cn)

        avg_act = True if len(obj_list) > 1 and idx == len(obj_list) - 1 else False
        if avg_act:
            msg["Name"].append("Avg")

        for metric in args.eval_metrics:
            val = metric_results[metric] * 100
            msg[metric] = msg.get(metric, [])
            msg[metric].append(val)
            if avg_act:
                msg[metric].append(sum(msg[metric]) / len(msg[metric]))

    tab = tabulate(msg, headers="keys", tablefmt="pipe", floatfmt=".1f", numalign="center", stralign="center")
    logger.info("\n" + tab)
    print("\n" + tab)


if __name__ == "__main__":
    main()
