"""Evaluate a bundled R1 MoE checkpoint with separate CoC routing and decode settings."""

import argparse
import csv
import logging
from pathlib import Path
from time import perf_counter

from trajectory_moe.evaluation.eval_moe import SAMPLE_ERRORS, add_model_arguments
from trajectory_moe.evaluation.samples import add_dataset_arguments, positive_int, select_samples
from trajectory_moe.inference.inference_moe import add_coc_arguments, evaluate_coc_sample, load_coc_evaluator

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    add_coc_arguments(parser)
    add_dataset_arguments(parser, chunk_start=101, chunk_end=103)
    parser.add_argument("--t0-us", type=int, default=10_000_000, help="Time for chunk-based runs")
    parser.add_argument("--num-clips", type=positive_int, help="Limit chunk-based runs")
    parser.add_argument("--output", type=Path, default=Path("eval_coc_moe_results.csv"))
    args = parser.parse_args()
    if args.checkpoint is None:
        parser.error("--checkpoint must point to a bundled AlpamayoR1MoE checkpoint")
    if args.manifest is not None and args.num_clips is not None:
        parser.error("--num-clips applies only to chunk-based runs")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    import torch
    from trajectory_moe.training.train_decoder_expert import AlpamayoTrainDataset, collate_fn

    samples, _ = select_samples(args, [args.t0_us])
    samples = samples[:args.num_clips]
    dataset = AlpamayoTrainDataset(samples=samples, data_root=args.data_root)
    evaluator = load_coc_evaluator(args)
    fields = ("clip_id", "t0_us", "router_input", "decoder_context", "seed", "num_traj_samples",
              "inference_steps", "expert_id", "min_ade", "coc", "total_s", "status", "error")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    succeeded = 0
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, (clip_id, t0_us) in enumerate(samples):
            row = {
                "clip_id": clip_id, "t0_us": t0_us, "router_input": args.router_input,
                "decoder_context": args.decoder_context, "seed": args.seed,
                "num_traj_samples": args.num_traj_samples,
                "inference_steps": args.inference_steps or evaluator[0].diffusion.num_inference_steps,
            }
            try:
                batch = collate_fn([dataset[index]])
                if torch.device(args.device).type == "cuda":
                    torch.cuda.synchronize(args.device)
                start = perf_counter()
                result, _, _ = evaluate_coc_sample(args, evaluator, batch, clip_id, t0_us)
                row.update(result, total_s=perf_counter() - start, status="ok")
                succeeded += 1
            except SAMPLE_ERRORS as exc:
                row.update(status="failed", error=str(exc))
                logger.warning("%s @ %d failed: %s", clip_id, t0_us, exc)
            writer.writerow(row)
            handle.flush()
    logger.info("Saved %s | successful %d/%d", args.output, succeeded, len(samples))
    if not succeeded:
        raise SystemExit("No successful segments. See the CSV for failure reasons.")


if __name__ == "__main__":
    main()
