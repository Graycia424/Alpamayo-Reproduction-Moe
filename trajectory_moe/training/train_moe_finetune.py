# -*- coding: utf-8 -*-
"""
本文件属于 Alpamayo 项目的轨迹 MoE 模块。
主要功能：基于 Alpamayo-R1 架构的 Macro-MoE 第三阶段核心任务：联合微调 (Joint Fine-tuning，单卡训练版本)。
将冻结的 VLM 与新训练的 Router 和若干 Experts 组合，利用 Gumbel-Softmax 实现可微分的端到端专家选择，联合优化路由损失(L_routing / 交叉熵)与轨迹损失(L_trajectory / Flow-matching MSE)。

【和其他文件的依赖调用关系】
向上依赖（调了谁）：
- 依赖 `train_decoder_expert.py` 获取轻量专家模型定义与配置。
- 依赖 `train_router.py` 获取路由器结构。
"""

from __future__ import annotations
import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, DynamicCache

from trajectory_moe.training.train_decoder_expert import (
    AlpamayoTrainDataset,
    build_model_with_light_expert,
    collate_fn,
    LIGHT_EXPERT_CFG,
    LIGHT_ACTION_IN_PROJ_CFG,
)
from trajectory_moe.training.train_router import ExpertRouter, RouterTrainDataset, router_collate_fn, get_vlm_last_hidden
from alpamayo_r1 import helper
from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)


def build_moe_model(model_dir: str, expert_paths: list[str], router_path: str,
                     num_experts: int, device: str, dtype: torch.dtype):
    """Build MoE model: VLM (frozen) + N experts + router (all trainable)."""
    import hydra.utils as hyu

    # Build base model to get VLM and action_space
    base_model = build_model_with_light_expert(model_dir, device, dtype)

    # Build N expert copies and load pretrained weights
    experts, in_projs, out_projs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
    expert_text_config = copy.deepcopy(base_model.vlm.config.text_config)
    for k, v in LIGHT_EXPERT_CFG.items():
        if k != "dtype":
            setattr(expert_text_config, k, v)

    for i, epath in enumerate(expert_paths):
        expert = AutoModel.from_config(expert_text_config).to(device=device, dtype=dtype)
        del expert.embed_tokens
        in_proj = hyu.instantiate(
            LIGHT_ACTION_IN_PROJ_CFG,
            in_dims=base_model.action_space.get_action_space_dims(),
            out_dim=LIGHT_EXPERT_CFG["hidden_size"],
        ).to(device=device, dtype=dtype)
        out_proj = nn.Linear(
            LIGHT_EXPERT_CFG["hidden_size"],
            base_model.action_space.get_action_space_dims()[-1],
        ).to(device=device, dtype=dtype)

        ckpt = torch.load(epath, map_location=device)
        expert.load_state_dict(ckpt["expert"])
        in_proj.load_state_dict(ckpt["action_in_proj"])
        out_proj.load_state_dict(ckpt["action_out_proj"])
        experts.append(expert)
        in_projs.append(in_proj)
        out_projs.append(out_proj)
        logger.info("Loaded expert %d from %s", i, epath)

    # Load router
    vlm_hidden_dim = base_model.vlm.config.text_config.hidden_size
    router = ExpertRouter(vlm_hidden_dim, num_experts).to(device=device, dtype=dtype)
    router.load_state_dict(torch.load(router_path, map_location=device))
    logger.info("Loaded router from %s", router_path)

    # Freeze VLM, unfreeze experts + router
    for p in base_model.parameters():
        p.requires_grad = False
    for m in [experts, in_projs, out_projs, router]:
        for p in m.parameters():
            p.requires_grad = True

    return base_model, experts, in_projs, out_projs, router


def flow_matching_inputs(gt_actions):
    """Use one interpolation time and noise sample per segment across experts."""
    t = torch.rand(gt_actions.shape[0], device=gt_actions.device, dtype=gt_actions.dtype)
    t = t.reshape(-1, *([1] * (gt_actions.ndim - 1)))
    noise = torch.randn_like(gt_actions)
    return (1 - t) * noise + t * gt_actions, t, gt_actions - noise


def route_weighted_fm_loss(expert_losses, weights):
    """Apply each segment's router weights before averaging over the batch."""
    return (torch.stack(expert_losses, dim=1) * weights).sum(dim=1).mean()


def compute_expert_fm_loss(model, expert, in_proj, out_proj, noisy, t, target, prefill_cache,
                           prefill_mask, rope_deltas):
    """Return one flow-matching loss per segment for this expert."""
    batch_size, num_tokens = noisy.shape[:2]
    seq_len = prefill_cache.get_seq_length()
    backbone = getattr(expert, "module", expert)
    cache = DynamicCache()
    for layer_idx, layer in enumerate(prefill_cache.layers[:len(backbone.layers)]):
        cache.update(layer.keys, layer.values, layer_idx)

    position_ids = torch.arange(num_tokens, device=noisy.device).view(1, 1, -1)
    position_ids = position_ids.expand(3, batch_size, -1) + seq_len
    if rope_deltas is not None:
        position_ids = position_ids + rope_deltas.reshape(1, batch_size, 1)
    attention_mask = noisy.new_zeros((batch_size, 1, num_tokens, seq_len + num_tokens))
    attention_mask[..., :seq_len].masked_fill_(~prefill_mask[:, None, None, :].bool(),
                                                torch.finfo(attention_mask.dtype).min)

    embeds = in_proj(noisy, t)
    if embeds.ndim == 2:
        embeds = embeds.reshape(batch_size, num_tokens, -1)
    forward_kwargs = {"is_causal": False} if model.config.expert_non_causal_attention else {}
    expert_out = expert(
        inputs_embeds=embeds, position_ids=position_ids, past_key_values=cache,
        attention_mask=attention_mask, use_cache=True, **forward_kwargs,
    )
    pred = out_proj(expert_out.last_hidden_state[:, -num_tokens:]).reshape_as(target)
    return F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)


def train(args):
    device = args.device
    dtype = torch.bfloat16

    expert_paths = [
        f"{args.expert_dir}/expert_{i}/checkpoint-9000/decoder_expert.pt" for i in range(args.num_experts)
    ]
    base_model, experts, in_projs, out_projs, router = build_moe_model(
        args.base_model_dir, expert_paths, args.router_path, args.num_experts, device, dtype
    )

    all_params = list(router.parameters())
    for m in [experts, in_projs, out_projs]:
        all_params.extend(m.parameters())
    optimizer = torch.optim.AdamW(all_params, lr=args.lr, weight_decay=args.weight_decay)

    trainable = sum(p.numel() for p in all_params)
    logger.info("MoE trainable parameters: %d (router + %d experts)", trainable, args.num_experts)

    processor = helper.get_processor(base_model.tokenizer)

    clip_index = pd.read_parquet(args.clip_index)
    clip_index = clip_index[clip_index["clip_is_valid"]]
    chunk_mask = (clip_index["chunk"] >= args.chunk_start) & (clip_index["chunk"] <= args.chunk_end)
    clip_ids = clip_index[chunk_mask].index.tolist()

    dataset = RouterTrainDataset(cluster_labels_path=args.cluster_labels, clip_ids=clip_ids, data_root=args.data_root)
    if not len(dataset):
        raise ValueError("No training segments with cluster labels in the selected chunks")
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=router_collate_fn,
    )

    step = 0
    while step < args.max_steps:
        for batch in dataloader:
            if step >= args.max_steps:
                break
            step += 1

            B = batch["ego_history_xyz"].shape[0]
            hist_xyz = batch["ego_history_xyz"].to(device)
            hist_rot = batch["ego_history_rot"].to(device)
            fut_xyz = batch["ego_future_xyz"].to(device)
            fut_rot = batch["ego_future_rot"].to(device)
            labels = batch["cluster_label"].to(device)

            gt_actions = base_model.action_space.traj_to_action(
                traj_history_xyz=hist_xyz[:, 0], traj_history_rot=hist_rot[:, 0],
                traj_future_xyz=fut_xyz[:, 0], traj_future_rot=fut_rot[:, 0],
            )

            all_input_ids, all_pixel_values, all_image_grid_thw = [], [], []
            for i in range(B):
                messages = helper.create_message(batch["image_frames"][i])
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=False,
                    continue_final_message=True, return_dict=True, return_tensors="pt",
                )
                all_input_ids.append(inputs["input_ids"].squeeze(0))
                if "pixel_values" in inputs:
                    all_pixel_values.append(inputs["pixel_values"].squeeze(0))
                if "image_grid_thw" in inputs:
                    all_image_grid_thw.append(inputs["image_grid_thw"].squeeze(0))

            max_len = max(ids.shape[0] for ids in all_input_ids)
            pad_id = base_model.tokenizer.pad_token_id or 0
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros(B, max_len, dtype=torch.long)
            for i, ids in enumerate(all_input_ids):
                L = ids.shape[0]
                input_ids[i, :L] = ids
                attention_mask[i, :L] = 1
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            vlm_kwargs: dict[str, Any] = {}
            if all_pixel_values:
                vlm_kwargs["pixel_values"] = torch.cat(all_pixel_values, dim=0).to(device)
            if all_image_grid_thw:
                vlm_kwargs["image_grid_thw"] = torch.cat(all_image_grid_thw, dim=0).to(device)

            traj_data = {"ego_history_xyz": hist_xyz, "ego_history_rot": hist_rot}

            with torch.autocast(device_type=device, dtype=dtype):
                fused_input_ids = base_model.fuse_traj_tokens(input_ids, traj_data)

                # Get VLM hidden state and KV cache in one pass
                with torch.no_grad():
                    vlm_out = base_model.vlm(
                        input_ids=fused_input_ids, attention_mask=attention_mask,
                        output_hidden_states=True, use_cache=True, **vlm_kwargs,
                    )
                hidden = vlm_out.hidden_states[-1]
                last_pos = attention_mask.sum(dim=1) - 1
                router_input = hidden[torch.arange(B, device=device), last_pos]
                prefill_cache = vlm_out.past_key_values

                # Router loss
                logits = router(router_input)
                loss_routing = F.cross_entropy(logits, labels)

                # Trajectory loss: Gumbel-Softmax weighted sum of per-expert FM losses
                weights = F.gumbel_softmax(logits, tau=args.gumbel_tau, hard=False)
                noisy, t, target = flow_matching_inputs(gt_actions)
                expert_losses = [
                    compute_expert_fm_loss(
                        base_model, expert, in_proj, out_proj, noisy, t, target, prefill_cache,
                        attention_mask, vlm_out.rope_deltas,
                    )
                    for expert, in_proj, out_proj in zip(experts, in_projs, out_projs, strict=True)
                ]
                loss_traj = route_weighted_fm_loss(expert_losses, weights)

                loss = loss_routing + args.alpha * loss_traj

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            optimizer.step()
            del prefill_cache

            if step % args.log_every == 0:
                acc = (logits.argmax(-1) == labels).float().mean().item()
                logger.info("step %d | loss %.4f (route %.4f + traj %.4f) | acc %.3f",
                            step, loss.item(), loss_routing.item(), loss_traj.item(), acc)
            if step % args.save_every == 0:
                _save_moe(router, experts, in_projs, out_projs,
                          Path(args.output_dir) / f"checkpoint-{step}")

    _save_moe(router, experts, in_projs, out_projs, Path(args.output_dir) / "final")
    logger.info("MoE fine-tuning complete.")


def _save_moe(router, experts, in_projs, out_projs, path: Path):
    path.mkdir(parents=True, exist_ok=True)
    torch.save(router.state_dict(), path / "router.pt")
    for i in range(len(experts)):
        torch.save({
            "expert": experts[i].state_dict(),
            "action_in_proj": in_projs[i].state_dict(),
            "action_out_proj": out_projs[i].state_dict(),
        }, path / f"expert_{i}.pt")
    logger.info("Saved MoE checkpoint to %s", path)


def main():
    parser = argparse.ArgumentParser(description="Joint fine-tune MoE (Router + Experts)")
    parser.add_argument("--expert-dir", type=str, default="./cluster_expert_checkpoints")
    parser.add_argument("--router-path", type=str, default="./router_checkpoints/final/router.pt")
    parser.add_argument("--cluster-labels", type=str, default="gt_clustering_results_3/cluster_labels.csv")
    parser.add_argument("--num-experts", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight for trajectory loss")
    parser.add_argument("--gumbel-tau", type=float, default=1.0, help="Gumbel-Softmax temperature")
    parser.add_argument("--base-model-dir", type=str, default="/path/to/models/Alpamayo-R1-10B")
    parser.add_argument("--output-dir", type=str, default="./moe_checkpoints")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--clip-index", type=str,
                        default="/path/to/data/PhysicalAI-Autonomous-Vehicles/clip_index.parquet")
    parser.add_argument("--chunk-start", type=int, default=0)
    parser.add_argument("--chunk-end", type=int, default=179)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
