"""Distribute an Alpamayo 1.5 batch evaluation across devices and merge its results."""

import argparse
import csv
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from cemare_moe.run_multiple_clips import DEFAULT_CHUNKS, RESULT_FIELDS
from trajectory_moe.evaluation.samples import read_manifest

logger = logging.getLogger(__name__)


def merge_results(paths, destination):
    keys = set()
    scores = []
    with destination.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for path in paths:
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames != RESULT_FIELDS:
                    raise ValueError(f"{path}: unexpected CSV columns")
                for row in reader:
                    key = (row["clip_id"], row["t0_us"], row["cameras_config"])
                    if key in keys:
                        raise ValueError(f"Duplicate segment in shard results: {key}")
                    keys.add(key)
                    writer.writerow(row)
                    if row["status"] == "ok":
                        scores.append(float(row["ade_no_nav"]))
    return len(keys), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--chunk-ids", default=DEFAULT_CHUNKS)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args, forwarded = parser.parse_known_args()
    reserved = {"--device", "--clip-ids", "--clips-file", "--exp-dir", "--results-csv", "--add-timestamp", "--no-add-timestamp"}
    if reserved.intersection(arg.split("=", 1)[0] for arg in forwarded):
        parser.error("Parallel input should use --manifest or --chunk-ids. The launcher sets shard paths and devices.")
    devices = list(dict.fromkeys(value.strip() for value in args.devices.split(",") if value.strip()))
    if not devices:
        parser.error("provide at least one device")
    if args.manifest is not None:
        items = read_manifest(args.manifest)
    else:
        items = list(dict.fromkeys(int(value.strip()) for value in args.chunk_ids.split(",") if value.strip()))
    if not items:
        parser.error("provide at least one segment or chunk")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output = args.output_dir / datetime.now().strftime("parallel_run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    processes = []
    try:
        for i, device in enumerate(devices):
            shard = items[i::len(devices)]
            if not shard:
                continue
            shard_dir = output / f"worker_{i}"
            shard_dir.mkdir()
            results = shard_dir / "results.csv"
            if args.manifest is not None:
                shard_manifest = shard_dir / "manifest.csv"
                with shard_manifest.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(("clip_id", "t0_us"))
                    writer.writerows(shard)
                selection = ["--manifest", str(shard_manifest)]
            else:
                selection = ["--chunk-ids", ",".join(map(str, shard))]
            command = [
                sys.executable, "-m", "cemare_moe.run_multiple_clips", *selection,
                "--device", device, "--exp-dir", str(shard_dir), "--results-csv", str(results),
                "--no-add-timestamp", *forwarded,
            ]
            processes.append((device, subprocess.Popen(command), results))

        failed_devices = []
        for device, process, _ in processes:
            code = process.wait()
            if code != 0:
                failed_devices.append(device)
                logger.error("Worker on %s exited with status %d", device, code)
    finally:
        for _, process, _ in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()

    paths = [path for _, _, path in processes if path.is_file()]
    destination = output / "results_merged_all.csv"
    recorded, scores = merge_results(paths, destination)
    logger.info("Merged %d shard files. Successful %d/%d recorded segments. Output: %s",
                len(paths), len(scores), recorded, destination)
    if args.manifest is not None:
        logger.info("Manifest coverage: %d/%d recorded, %d/%d successful",
                    recorded, len(items), len(scores), len(items))
    if scores:
        logger.info("Mean minADE_6 of successful segments: %.4f m", sum(scores) / len(scores))
    if failed_devices or not scores:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
