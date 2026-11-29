"""按未来 6.4 秒的横向位移为片段标注驾驶场景。"""

import argparse
import csv
import logging
import math
from pathlib import Path

from cemare_moe.camera_presets import CAMERA_PRESETS
from cemare_moe.run_multiple_clips import add_chunk_arguments, load_chunk_clip_ids

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_chunk_arguments(parser)
    parser.add_argument("--output-csv", type=Path, default=Path("clip_labels.csv"))
    parser.add_argument("--cameras-config", choices=CAMERA_PRESETS, default="1_cam")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    clip_ids = load_chunk_clip_ids(args)
    if not clip_ids:
        raise SystemExit("未找到符合条件的片段。")

    from cemare_moe.inference_ade import Config, build_dataset

    config = Config(data_root=args.data_root, cameras_config=args.cameras_config, device=args.device)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    labeled = 0
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clip_id", "final_x_offset", "final_y_offset", "scenario"])
        for clip_id in clip_ids:
            config.clip_id = clip_id
            try:
                data = build_dataset(config)
                final_x, final_y = data["ego_future_xyz"][0, 0, -1, :2].tolist()
                if not (math.isfinite(final_x) and math.isfinite(final_y)):
                    raise ValueError("轨迹终点坐标不是有限值")
            except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
                logger.warning("读取片段 %s 失败: %s", clip_id, exc)
                continue

            if final_y > 2.5:
                scenario = "Turn Left / Lane Change Left"
            elif final_y < -2.5:
                scenario = "Turn Right / Lane Change Right"
            else:
                scenario = "Keep Lane / Straight"
            writer.writerow([clip_id, f"{final_x:.3f}", f"{final_y:.3f}", scenario])
            labeled += 1

    logger.info("已标注 %d/%d 个片段，输出到 %s", labeled, len(clip_ids), args.output_csv)
    if not labeled:
        raise SystemExit("所选片段均未能生成标签。")


if __name__ == "__main__":
    main()
