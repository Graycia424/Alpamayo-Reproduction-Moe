"""Run a camera preset on a fixed list of segments, loading Alpamayo 1.5 once."""

import argparse
import csv
import logging
from datetime import datetime
from pathlib import Path

from cemare_moe.camera_presets import CAMERA_PRESETS
from trajectory_moe.evaluation.models import load_model
from trajectory_moe.evaluation.samples import positive_int, read_manifest, sample_seed

logger = logging.getLogger(__name__)
DEFAULT_CHUNKS = "10,20,30,40,50,60,70,80,90,100"
RESULT_FIELDS = ["clip_id", "t0_us", "cameras_config", "camera_names", "seed", "num_traj_samples",
                 "ade_no_nav", "status", "error"]


def add_chunk_arguments(parser):
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--clip-index", type=Path)
    parser.add_argument("--chunk-ids", default=DEFAULT_CHUNKS)
    parser.add_argument("--num-clips", type=positive_int, default=100, help="Maximum clips per chunk")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--manifest", type=Path, help="CSV of clip_id,t0_us observation keys")
    source.add_argument("--clip-ids", help="Comma-separated clip IDs at --t0-us")
    source.add_argument("--clips-file", type=Path, help="Text file with one clip ID per line")
    add_chunk_arguments(parser)
    parser.add_argument("--t0-us", type=int, default=10_000_000)
    parser.add_argument("--model-dir", type=Path, default=Path("/path/to/data/Alpamayo-1.5-10B"))
    parser.add_argument("--vlm-dir", type=Path)
    parser.add_argument("--cameras-config", choices=CAMERA_PRESETS, default="1_cam")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--results-csv", type=Path)
    parser.add_argument("--exp-dir", type=Path)
    parser.add_argument("--add-timestamp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_chunk_clip_ids(args):
    """Read valid clip IDs in requested chunk order, up to the per-chunk limit."""
    import pandas as pd
    from dataset import resolve_clip_index

    index = pd.read_parquet(resolve_clip_index(args.data_root, args.clip_index))
    if "clip_is_valid" in index.columns:
        index = index.loc[index["clip_is_valid"]]
    chunks = index["chunk"] if "chunk" in index.columns else index.index.get_level_values("chunk")
    clip_ids = []
    for chunk in dict.fromkeys(int(value) for value in args.chunk_ids.split(",") if value.strip()):
        selected = index.loc[chunks == chunk]
        if "clip_id" in selected.columns:
            ids = selected["clip_id"]
        else:
            level = "clip_id" if "clip_id" in selected.index.names else 0
            ids = selected.index.get_level_values(level)
        clip_ids.extend(ids[:args.num_clips])
    return list(dict.fromkeys(clip_id.strip() for clip_id in clip_ids if clip_id.strip()))


def load_segments(args):
    if args.manifest is not None:
        return read_manifest(args.manifest)
    if args.clip_ids is not None:
        clip_ids = args.clip_ids.split(",")
    elif args.clips_file is not None:
        clip_ids = args.clips_file.read_text(encoding="utf-8-sig").splitlines()
    else:
        return [(clip_id, args.t0_us) for clip_id in load_chunk_clip_ids(args)]
    return list(dict.fromkeys((clip_id.strip(), args.t0_us) for clip_id in clip_ids if clip_id.strip()))


def main():
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    segments = load_segments(args)
    if not segments:
        raise SystemExit("No clips specified.")

    from alpamayo1_5 import helper
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from cemare_moe.inference_ade import Config, build_dataset, run_model, compute_min_ade_6
    from trajectory_moe.evaluation.eval_moe import SAMPLE_ERRORS

    output = args.exp_dir or args.output_dir
    csv_path = args.results_csv
    if args.add_timestamp:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = output / stamp
        if csv_path is not None:
            csv_path = csv_path.with_stem(f"{csv_path.stem}_{stamp}")
    csv_path = csv_path or (output / "results.csv")
    output.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    config = Config(model_dir=args.model_dir, data_root=args.data_root, device=args.device,
                    cameras_config=args.cameras_config, visualize=args.visualize)
    model = load_model(Alpamayo1_5, config.model_dir, config.dtype, vlm_dir=args.vlm_dir).to(config.device).eval()
    processor = helper.get_processor(model.tokenizer, args.vlm_dir)
    scores = []
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for i, (config.clip_id, config.t0_us) in enumerate(segments, start=1):
            row = {"clip_id": config.clip_id, "t0_us": config.t0_us, "cameras_config": config.cameras_config,
                   "seed": args.seed, "num_traj_samples": 6}
            try:
                data = build_dataset(config)
                row["camera_names"] = "|".join(data["camera_names"])
                pred, _, _ = run_model(
                    model, processor, data, config.device, config.dtype,
                    seed=sample_seed(args.seed, config.clip_id, config.t0_us),
                )
                score = float(compute_min_ade_6(pred.float().cpu().numpy(), data["ego_future_xyz"].numpy())[0])
                row.update(ade_no_nav=score, status="ok")
                scores.append(score)
            except SAMPLE_ERRORS as exc:
                row.update(status="failed", error=str(exc))
                logger.warning("Segment %s @ %s failed: %s", config.clip_id, config.t0_us, exc)
            writer.writerow(row)
            handle.flush()

            if row["status"] == "ok" and config.visualize:
                from matplotlib import pyplot as plt
                from alpamayo1_5.viz_utils import make_camera_grid, plot_bev_comparison

                try:
                    fig = plot_bev_comparison(
                        pred_with_nav=None, pred_no_nav=pred.float(), pred_counterfactual=None,
                        nav_text=None, nav_text_swapped=None, gt_future_xyz=data["ego_future_xyz"],
                        camera_images=make_camera_grid(data["image_frames"], data["camera_indices"]),
                        title=f"{config.clip_id} at {config.t0_us} us",
                    )
                    try:
                        fig.savefig(output / f"{config.clip_id}_{config.t0_us}_bev.png", dpi=150, bbox_inches="tight")
                    finally:
                        plt.close(fig)
                except SAMPLE_ERRORS as exc:
                    logger.warning("Could not draw segment %s @ %s: %s", config.clip_id, config.t0_us, exc)
            logger.info("%d/%d %s @ %d: %s", i, len(segments), config.clip_id, config.t0_us,
                        row.get("ade_no_nav", row["status"]))

    logger.info("Saved %s | successful %d/%d", csv_path, len(scores), len(segments))
    if not scores:
        raise SystemExit("No successful evaluations. See the output CSV for failure reasons.")
    logger.info("Mean minADE_6 of successful segments: %.4f m", sum(scores) / len(scores))


if __name__ == "__main__":
    main()
