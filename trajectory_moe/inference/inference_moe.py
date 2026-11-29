"""Generate an R1 MoE bird's-eye-view demo for one local segment."""

import argparse
import logging
from pathlib import Path

from trajectory_moe.evaluation.eval_moe import add_model_arguments, evaluate_sample, load_evaluator
from trajectory_moe.evaluation.models import load_model
from trajectory_moe.evaluation.samples import initial_noise, sample_seed

logger = logging.getLogger(__name__)


def add_coc_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, help="Bundled AlpamayoR1MoE checkpoint")
    parser.add_argument("--router-input", choices=("coc-image", "image-only"), default="coc-image")
    parser.add_argument("--decoder-context", choices=("coc", "prefill"), default="coc")
    parser.add_argument("--router-checkpoint", type=Path,
                        help="Router weights trained for the selected input mode")


def load_coc_evaluator(args):
    import torch

    from alpamayo_r1 import helper
    from alpamayo_r1.models.alpamayo_r1_moe import AlpamayoR1MoE

    if args.router_input == "image-only" and args.router_checkpoint is None:
        raise ValueError("Image-only routing requires its own --router-checkpoint")
    dtype = torch.bfloat16
    model, info = load_model(
        AlpamayoR1MoE, args.checkpoint, dtype, vlm_dir=args.vlm_dir, output_loading_info=True,
    )
    if any(key.startswith(("experts.", "action_in_projs.", "action_out_projs.")) for key in info["missing_keys"]):
        raise ValueError(f"{args.checkpoint} is missing bundled MoE decoder weights")
    if args.router_checkpoint is not None:
        checkpoint = torch.load(args.router_checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("router_input") != args.router_input:
            raise ValueError(f"Router checkpoint must declare router_input={args.router_input}")
        model.router.load_state_dict(checkpoint["state_dict"])
    elif any(key.startswith("router.") for key in info["missing_keys"]):
        raise ValueError("Bundled checkpoint is missing router weights")
    return model.to(args.device).eval(), helper.get_processor(model.tokenizer, args.vlm_dir)


def evaluate_coc_sample(args, evaluator, batch, clip_id, t0_us):
    import numpy as np
    import torch

    from alpamayo_r1 import helper

    model, processor = evaluator
    device = torch.device(args.device)
    tokenized = processor.apply_chat_template(
        helper.create_message(batch["image_frames"][0]),
        tokenize=True, add_generation_prompt=False, continue_final_message=True,
        return_dict=True, return_tensors="pt",
    )
    inputs = helper.to_device({
        "tokenized_data": tokenized, "ego_history_xyz": batch["ego_history_xyz"],
        "ego_history_rot": batch["ego_history_rot"],
    }, device)
    noise = initial_noise(model, args.num_traj_samples, sample_seed(args.seed, clip_id, t0_us), device)
    torch.manual_seed(sample_seed(args.seed + 1, clip_id, t0_us))
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        pred, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            inputs, num_traj_samples=args.num_traj_samples, return_extra=True,
            use_coc_for_routing=args.router_input == "coc-image",
            use_coc_for_decoding=args.decoder_context == "coc",
            routing_checkpoint=args.router_input,
            diffusion_kwargs={"initial_noise": noise, "inference_step": args.inference_steps},
        )
    predictions = pred[0, 0, :, :, :2].float().cpu().numpy()
    gt = batch["ego_future_xyz"][0, 0, :, :2].numpy()
    ades = np.linalg.norm(predictions - gt[None], axis=-1).mean(axis=-1)
    if not np.isfinite(ades).all():
        raise ValueError("non-finite trajectory error")
    return {
        "expert_id": int(extra["expert_idx"][0]), "min_ade": float(ades.min()),
        "coc": str(extra["cot"][0, 0, 0]),
    }, gt, predictions


def save_bev(path, gt, predictions, title):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    try:
        for index, prediction in enumerate(predictions):
            ax.plot(prediction[:, 0], prediction[:, 1], color="tab:blue", alpha=0.5,
                    label="Predicted candidates" if index == 0 else None)
        ax.plot(gt[:, 0], gt[:, 1], color="black", label="Ground truth")
        ax.set(xlabel="Ego x (m)", ylabel="Ego y (m)", title=title, aspect="equal")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_coc_arguments(parser)
    parser.add_argument("--clip-id", default="5e18888d-03d7-4a56-b7c4-32492fb6b070")
    parser.add_argument("--t0-us", type=int, default=10_000_000)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-image", type=Path, default=Path("moe_trajectory.png"))
    parser.add_argument("--extracted-frame", type=Path, help="Optional front-wide frame at the observation time")
    args = parser.parse_args()

    from trajectory_moe.training.train_decoder_expert import AlpamayoTrainDataset, collate_fn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset = AlpamayoTrainDataset(samples=[(args.clip_id, args.t0_us)], data_root=args.data_root)
    batch = collate_fn([dataset[0]])
    if args.checkpoint is None:
        args.mode = "top1"
        rows, gt, trajectories = evaluate_sample(
            args, load_evaluator(args), batch, args.clip_id, args.t0_us, save_trajectories=True,
        )
        row = rows[0]
        if row["status"] != "ok":
            raise SystemExit(row["error"])
        predictions = trajectories[row["expert_id"]]
        mode = "prefill Top-1"
    else:
        row, gt, predictions = evaluate_coc_sample(
            args, load_coc_evaluator(args), batch, args.clip_id, args.t0_us,
        )
        mode = f"{args.router_input} / {args.decoder_context}"
    title = f"{mode} | expert {row['expert_id']} | minADE {row['min_ade']:.3f} m"
    save_bev(args.output_image, gt, predictions, title)
    if args.extracted_frame is not None:
        from PIL import Image

        frame = batch["image_frames"][0][2 * dataset.num_frames - 1].permute(1, 2, 0).numpy()
        args.extracted_frame.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(args.extracted_frame)
    logger.info("%s | BEV saved to %s", title, args.output_image)


if __name__ == "__main__":
    main()
