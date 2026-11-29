"""Evaluate the original Alpamayo R1 on explicit segments or a range of dataset chunks."""

import argparse
import logging
from pathlib import Path

from trajectory_moe.evaluation.models import load_model
from trajectory_moe.evaluation.samples import add_dataset_arguments, initial_noise, positive_int, sample_seed, select_samples

logger = logging.getLogger(__name__)
DEFAULT_OFFSETS = (2_000_000, 6_000_000, 10_000_000)


def evaluate(args, *, checkpoint=None):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader

    from alpamayo_r1 import helper
    from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
    from trajectory_moe.evaluation.eval_moe import SAMPLE_ERRORS
    from trajectory_moe.training.train_decoder_expert import AlpamayoTrainDataset, collate_fn

    samples, chunks = select_samples(args, DEFAULT_OFFSETS)
    device = torch.device(args.device)
    dtype = torch.bfloat16
    if checkpoint is None:
        model = load_model(AlpamayoR1, args.model_dir, dtype, vlm_dir=args.vlm_dir).to(device)
    else:
        from trajectory_moe.training.train_single_expert import build_model_with_light_expert

        model = build_model_with_light_expert(str(args.model_dir), args.device, dtype, vlm_dir=args.vlm_dir)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.expert.load_state_dict(state["expert"])
        model.action_in_proj.load_state_dict(state["action_in_proj"])
        model.action_out_proj.load_state_dict(state["action_out_proj"])
    model.eval()
    processor = helper.get_processor(model.tokenizer, args.vlm_dir)
    dataset = AlpamayoTrainDataset(samples=samples, data_root=args.data_root)
    batches = iter(DataLoader(dataset, batch_size=1, num_workers=args.num_workers, collate_fn=collate_fn))

    results = []
    for index, (clip_id, t0_us) in enumerate(samples):
        noise_seed = sample_seed(args.seed, clip_id, t0_us)
        row = {"clip_id": clip_id, "t0_us": t0_us, "chunk": chunks.get(clip_id), "seed": args.seed,
               "noise_seed": noise_seed, "num_traj_samples": args.num_traj_samples,
               "inference_steps": args.inference_steps or model.diffusion.num_inference_steps}
        try:
            batch = next(batches)
            inputs = processor.apply_chat_template(
                helper.create_message(batch["image_frames"][0]),
                tokenize=True, add_generation_prompt=False, continue_final_message=True,
                return_dict=True, return_tensors="pt",
            )
            model_inputs = helper.to_device({
                "tokenized_data": inputs,
                "ego_history_xyz": batch["ego_history_xyz"],
                "ego_history_rot": batch["ego_history_rot"],
            }, device)
            noise = initial_noise(model, args.num_traj_samples, noise_seed, device)
            torch.manual_seed(sample_seed(args.seed + 1, clip_id, t0_us))
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=dtype):
                pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=model_inputs, num_traj_samples=args.num_traj_samples, return_extra=True,
                    diffusion_kwargs={"initial_noise": noise, "inference_step": args.inference_steps},
                )
            gt_xy = batch["ego_future_xyz"][0, 0, :, :2].numpy()
            pred_xy = pred_xyz[0, 0, :, :, :2].float().cpu().numpy()
            ade = np.linalg.norm(pred_xy - gt_xy[None], axis=-1).mean(axis=-1)
            if not np.isfinite(ade).all():
                raise ValueError("non-finite trajectory error")
            row.update(status="ok", error="", min_ade=float(ade.min()), coc=extra["cot"][0, 0, 0])
        except SAMPLE_ERRORS as exc:
            row.update(status="failed", error=str(exc))
        if (index + 1) % args.log_every == 0 or row["status"] == "failed":
            logger.info("%d/%d %s @ %d: %s", index + 1, len(samples), clip_id, t0_us,
                        row.get("min_ade", row.get("error")))
        results.append(row)

    df = pd.DataFrame(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    ok = df.loc[df["status"] == "ok"]
    if ok.empty:
        raise SystemExit(f"No successful evaluations. See {args.output} for failure reasons.")
    logger.info("Saved %s | successful %d/%d | mean minADE %.4f m",
                args.output, len(ok), len(df), ok["min_ade"].mean())


def add_arguments(parser, output):
    parser.add_argument("--model-dir", "--base-model-dir", type=Path,
                        default=Path("/path/to/models/Alpamayo-R1-10B"))
    parser.add_argument("--vlm-dir", type=Path, help="Optional local Qwen3-VL processor/config directory")
    add_dataset_arguments(parser, chunk_start=101, chunk_end=110)
    parser.add_argument("--num-traj-samples", type=positive_int, default=6)
    parser.add_argument("--inference-steps", type=positive_int)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--log-every", type=positive_int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, "eval_samples_results.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    evaluate(args)


if __name__ == "__main__":
    main()
