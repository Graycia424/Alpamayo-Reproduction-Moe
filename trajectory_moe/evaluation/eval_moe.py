"""Evaluate prefill Top-1 routing, one fixed expert or every expert on the same segments."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
from time import perf_counter

from trajectory_moe.evaluation.models import load_model
from trajectory_moe.evaluation.samples import add_dataset_arguments, initial_noise, positive_int, sample_seed, select_samples

logger = logging.getLogger(__name__)
SAMPLE_ERRORS = (OSError, RuntimeError, ValueError, KeyError, IndexError)
DEFAULT_LABELS = Path("gt_clustering_results_199/cluster_labels.csv")


def sample_from_expert(model, expert, in_proj, out_proj, prefill_cache,
                       hist_xyz, hist_rot, num_samples, device, dtype,
                       *, noise=None, inference_steps=None, rope_deltas=None):
    """Sample from the chosen expert with an independent copy of the prefill cache."""
    import torch
    from transformers import DynamicCache

    batch_size = hist_xyz.shape[0]
    action_dims = model.action_space.get_action_space_dims()
    num_diffusion_tokens = action_dims[0]
    seq_len = prefill_cache.get_seq_length()
    expanded_cache = DynamicCache()
    for layer_idx, layer in enumerate(prefill_cache.layers[:len(expert.layers)]):
        expanded_cache.update(
            layer.keys.repeat_interleave(num_samples, dim=0),
            layer.values.repeat_interleave(num_samples, dim=0),
            layer_idx,
        )

    position_offset = seq_len
    if rope_deltas is not None:
        position_offset = seq_len + rope_deltas.reshape(1, batch_size, 1).repeat_interleave(num_samples, dim=1)
    position_ids = (
        torch.arange(num_diffusion_tokens, device=device)
        .view(1, 1, -1)
        .expand(3, batch_size * num_samples, -1)
        + position_offset
    )
    attn_mask = torch.zeros(
        (batch_size * num_samples, 1, num_diffusion_tokens, seq_len + num_diffusion_tokens),
        dtype=dtype, device=device,
    )
    fwd_kwargs = {"is_causal": False} if model.config.expert_non_causal_attention else {}

    def step_fn(x, t):
        t_bc = t[:, None, None] if t.ndim == 1 else t
        embeds = in_proj(x, t_bc)
        if embeds.ndim == 2:
            embeds = embeds.reshape(x.shape[0], num_diffusion_tokens, -1)
        out = expert(
            inputs_embeds=embeds, position_ids=position_ids,
            past_key_values=expanded_cache, attention_mask=attn_mask,
            use_cache=True, **fwd_kwargs,
        )
        expanded_cache.crop(seq_len)
        return out_proj(out.last_hidden_state[:, -num_diffusion_tokens:]).reshape(-1, *action_dims)

    sampled = model.diffusion.sample(
        batch_size=batch_size * num_samples, step_fn=step_fn, device=device,
        initial_noise=noise, inference_step=inference_steps,
    )
    hist_xyz = hist_xyz.repeat_interleave(num_samples, dim=0)
    hist_rot = hist_rot.repeat_interleave(num_samples, dim=0)
    pred_xyz, _ = model.action_space.action_to_traj(sampled, hist_xyz, hist_rot)
    return pred_xyz.reshape(batch_size, num_samples, *pred_xyz.shape[1:])


def load_evaluator(args):
    import hydra.utils as hyu
    import torch
    from torch import nn
    from transformers import AutoModel

    from alpamayo_r1 import helper
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from trajectory_moe.training.train_decoder_expert import LIGHT_ACTION_IN_PROJ_CFG, LIGHT_EXPERT_CFG
    from trajectory_moe.training.train_router import ExpertRouter

    dtype = torch.bfloat16
    model = load_model(AlpamayoR1, args.base_model_dir, dtype, vlm_dir=args.vlm_dir)
    # This path reuses the VLM and action space, and decodes with the separate checkpoints.
    del model.expert, model.action_in_proj, model.action_out_proj
    model = model.to(device=args.device, dtype=dtype).eval()

    expert_config = copy.deepcopy(model.vlm.config.text_config)
    for key, value in LIGHT_EXPERT_CFG.items():
        if key != "dtype":
            setattr(expert_config, key, value)

    experts = {}
    action_dims = model.action_space.get_action_space_dims()
    moe_dir = Path(args.moe_dir)
    # Both online modes keep the same experts resident.
    for expert_id in range(args.num_experts):
        checkpoint = torch.load(moe_dir / f"expert_{expert_id}.pt", map_location="cpu", weights_only=True)
        expert = AutoModel.from_config(expert_config)
        del expert.embed_tokens
        in_proj = hyu.instantiate(LIGHT_ACTION_IN_PROJ_CFG, in_dims=action_dims, out_dim=expert_config.hidden_size)
        out_proj = nn.Linear(expert_config.hidden_size, action_dims[-1])
        modules = (expert, in_proj, out_proj)
        for module, key in zip(modules, ("expert", "action_in_proj", "action_out_proj"), strict=True):
            module.load_state_dict(checkpoint[key])
            module.to(device=args.device, dtype=dtype).eval()
        experts[expert_id] = modules

    router = None
    if args.mode == "top1":
        router = ExpertRouter(model.vlm.config.text_config.hidden_size, args.num_experts)
        router.load_state_dict(torch.load(moe_dir / "router.pt", map_location="cpu", weights_only=True))
        router.to(device=args.device, dtype=dtype).eval()
    return model, experts, router, helper.get_processor(model.tokenizer, args.vlm_dir)


def evaluate_sample(args, evaluator, batch, clip_id, t0_us, *, save_trajectories=False):
    import numpy as np
    import torch

    from alpamayo_r1 import helper

    model, experts, router, processor = evaluator
    device = torch.device(args.device)
    dtype = torch.bfloat16

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()

    images = batch["image_frames"][0]
    inputs = processor.apply_chat_template(
        helper.create_message(images), tokenize=True, add_generation_prompt=False,
        continue_final_message=True, return_dict=True, return_tensors="pt",
    )
    inputs = helper.to_device(dict(inputs), device)
    input_ids = inputs.pop("input_ids")
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))
    history = {name: batch[name].to(device) for name in ("ego_history_xyz", "ego_history_rot")}
    gt_xy = batch["ego_future_xyz"][0, 0, :, :2].numpy()
    noise_seed = sample_seed(args.seed, clip_id, t0_us)
    noise = initial_noise(model, args.num_traj_samples, noise_seed, device)
    sync()
    before_prefill = perf_counter()

    rows, trajectories = [], {}
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype):
        input_ids = model.fuse_traj_tokens(input_ids, history)
        output = model.vlm(
            input_ids=input_ids, output_hidden_states=router is not None, use_cache=True, **inputs,
        )
        sync()
        after_prefill = perf_counter()

        if router is not None:
            last_valid = attention_mask[0].nonzero()[-1, 0]
            selected = (router(output.hidden_states[-1][:, last_valid]).argmax(dim=-1).item(),)
        elif args.mode == "fixed":
            selected = (args.fixed_expert,)
        else:
            selected = experts.keys()
        sync()
        after_routing = perf_counter()

        for expert_id in selected:
            begin_decode = perf_counter()
            try:
                pred = sample_from_expert(
                    model, *experts[expert_id], output.past_key_values,
                    history["ego_history_xyz"][:, 0], history["ego_history_rot"][:, 0],
                    args.num_traj_samples, device, dtype, noise=noise,
                    inference_steps=args.inference_steps, rope_deltas=output.rope_deltas,
                )
                sync()
                end_decode = perf_counter()
                pred_xy = pred[0, :, :, :2].float().cpu().numpy()
                ades = np.linalg.norm(pred_xy - gt_xy[None], axis=-1).mean(axis=-1)
                if not np.isfinite(ades).all():
                    raise ValueError("non-finite trajectory error")
                if save_trajectories:
                    trajectories[expert_id] = pred_xy
                rows.append({
                    "expert_id": expert_id, "pred_cluster": expert_id,
                    "status": "ok", "error": "", "min_ade": float(ades.min()),
                    "candidate_ades": json.dumps(ades.tolist()),
                    "preprocess_s": before_prefill - started,
                    "prefill_s": after_prefill - before_prefill,
                    "routing_s": after_routing - after_prefill if router is not None else 0.0,
                    "decode_s": end_decode - begin_decode,
                    "total_s": end_decode - started if args.mode != "all" else None,
                    "peak_allocated_bytes": (
                        torch.cuda.max_memory_allocated(device)
                        if device.type == "cuda" and args.mode != "all" else None
                    ),
                })
            except SAMPLE_ERRORS as exc:
                rows.append({"expert_id": expert_id, "status": "failed", "error": str(exc)})
    return rows, gt_xy, trajectories


def evaluate(args):
    import pandas as pd
    from torch.utils.data import DataLoader

    from trajectory_moe.training.train_decoder_expert import AlpamayoTrainDataset, collate_fn

    labels = {}
    label_path = args.cluster_labels
    if label_path is None and args.manifest is None:
        label_path = DEFAULT_LABELS
    if label_path is not None:
        frame = pd.read_csv(label_path)
        labels = {(row.clip_id, int(row.t0_us)): int(row.cluster_label) for row in frame.itertuples()}
    offsets = sorted({t0_us for _, t0_us in labels}) if labels else (2_000_000, 6_000_000, 10_000_000)
    samples, _ = select_samples(args, offsets)
    if args.manifest is None and labels:
        samples = [key for key in samples if key in labels]
    if not samples:
        raise ValueError("No evaluation segments after applying the cluster labels")

    dataset = AlpamayoTrainDataset(samples=samples, data_root=args.data_root)
    batches = iter(DataLoader(dataset, batch_size=1, shuffle=False,
                              num_workers=args.num_workers, collate_fn=collate_fn))
    evaluator = load_evaluator(args)
    inference_steps = args.inference_steps or evaluator[0].diffusion.num_inference_steps
    results = []
    for index, (clip_id, t0_us) in enumerate(samples):
        label = labels.get((clip_id, t0_us))
        try:
            batch = next(batches)
            rows, gt_xy, trajectories = evaluate_sample(
                args, evaluator, batch, clip_id, t0_us, save_trajectories=args.save_trajectories is not None,
            )
        except SAMPLE_ERRORS as exc:
            ids = range(args.num_experts) if args.mode == "all" else (args.fixed_expert,)
            rows = [{"expert_id": i, "status": "failed", "error": str(exc)} for i in ids]
        else:
            if trajectories:
                import numpy as np

                args.save_trajectories.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    args.save_trajectories / f"{clip_id}_{t0_us}_{args.seed}_{args.mode}.npz",
                    gt_xy=gt_xy, **{f"expert_{eid}": value for eid, value in trajectories.items()},
                )
        for row in rows:
            row.update({
                "clip_id": clip_id, "t0_us": t0_us, "gt_cluster": label,
                "mode": args.mode, "seed": args.seed,
                "noise_seed": sample_seed(args.seed, clip_id, t0_us),
                "num_experts": args.num_experts, "num_traj_samples": args.num_traj_samples,
                "inference_steps": inference_steps,
                "device": args.device, "dtype": "bfloat16", "warmup": index < args.warmup,
                "router_correct": (
                    int(label == row["expert_id"])
                    if args.mode == "top1" and label is not None and row["status"] == "ok" else None
                ),
            })
            results.append(row)
        logger.info("%d/%d %s @ %d: %s", index + 1, len(samples), clip_id, t0_us,
                    ", ".join(f"{row['expert_id']}={row.get('min_ade', row['status'])}" for row in rows))

    df = pd.DataFrame(results)
    for field in ("expert_id", "pred_cluster", "gt_cluster", "router_correct", "peak_allocated_bytes"):
        df[field] = pd.array([row.get(field) for row in results], dtype="Int64")
    for field in ("min_ade", "total_s"):
        if field not in df:
            df[field] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    ok = df.loc[df["status"] == "ok"]
    logger.info("Saved %d rows to %s (%d successful)", len(df), args.output, len(ok))
    if ok.empty:
        raise SystemExit("No successful evaluations. See the output CSV for failure reasons.")
    logger.info("Mean minADE: %.4f m", ok["min_ade"].mean())
    hits = ok["router_correct"].dropna()
    if not hits.empty:
        logger.info("Routing-label accuracy: %.2f%% (%d/%d)", 100 * hits.mean(), hits.sum(), len(hits))
    timed = ok.loc[~ok["warmup"], "total_s"].dropna()
    if not timed.empty:
        logger.info("Model-side latency (data loading excluded): P50 %.3f s, P95 %.3f s",
                    timed.quantile(0.50), timed.quantile(0.95))


def add_model_arguments(parser):
    parser.add_argument("--base-model-dir", "--model-dir", type=Path,
                        default=Path("/path/to/models/Alpamayo-R1-10B"))
    parser.add_argument("--moe-dir", type=Path, default=Path("./moe_checkpoints/checkpoint-1250"))
    parser.add_argument("--vlm-dir", type=Path, help="Optional local Qwen3-VL processor/config directory")
    parser.add_argument("--num-experts", type=positive_int, default=3)
    parser.add_argument("--num-traj-samples", type=positive_int, default=6)
    parser.add_argument("--inference-steps", type=positive_int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_dataset_arguments(parser, chunk_start=180, chunk_end=189)
    parser.add_argument("--mode", choices=("top1", "fixed", "all"), default="top1")
    parser.add_argument("--fixed-expert", type=int, help="Expert ID fixed before testing")
    parser.add_argument("--cluster-labels", type=Path, help="Optional labels for manifest-based runs")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1, help="Initial segments excluded from latency quantiles")
    parser.add_argument("--output", type=Path, default=Path("eval_moe_results.csv"))
    parser.add_argument("--save-trajectories", type=Path, help="Optional directory for per-segment BEV inputs")
    args = parser.parse_args()
    if args.mode == "fixed" and (args.fixed_expert is None or not 0 <= args.fixed_expert < args.num_experts):
        parser.error("--mode fixed requires --fixed-expert in the configured expert range")
    if args.warmup < 0 or args.num_workers < 0:
        parser.error("--warmup and --num-workers must be nonnegative")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    evaluate(args)


if __name__ == "__main__":
    main()
