"""Recompute routing and trajectory metrics from the four bundled historical CSVs."""

import csv
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent


def read_segments(filename):
    """Index the sample rows preceding the optional historical summary footer."""
    segments = {}
    with (HERE / filename).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row["chunk"] == "=== SUMMARY ===":
                footer_labels = [tail["chunk"].partition(":")[0] for tail in reader]
                if footer_labels != ["Samples", "Min ADE Mean", "Std Dev"]:
                    raise ValueError(f"{filename}: unexpected rows after the summary marker")
                break
            clip_id = row["clip_id"].strip()
            time_us = int(row["t0_us"])
            error = float(row["min_ade"])
            key = (clip_id, time_us)
            if not clip_id or time_us < 0 or not math.isfinite(error) or error < 0:
                raise ValueError(f"{filename}:{reader.line_num}: invalid segment or minADE")
            if key in segments:
                raise ValueError(f"{filename}:{reader.line_num}: duplicate segment {key}")
            segments[key] = row
    if not segments:
        raise ValueError(f"{filename}: no segment rows")
    return segments


def main():
    moe = read_segments("eval_moe_results.csv")
    labels = Counter()
    hits = 0
    for row in moe.values():
        label, predicted = float(row["gt_cluster"]), float(row["pred_cluster"])
        if label not in (0, 1, 2) or predicted not in (0, 1, 2):
            raise ValueError(f"Invalid cluster ID at {row['clip_id']}, {row['t0_us']}")
        labels[int(label)] += 1
        hits += predicted == label

    count = len(moe)
    majority, baseline_hits = labels.most_common(1)[0]
    gain = hits - baseline_hits
    print(f"Router matches: {hits:,}/{count:,} ({100 * hits / count:.2f}%)")
    print(f"Always choose expert {majority}: {baseline_hits:,}/{count:,} ({100 * baseline_hits / count:.2f}%)")
    print(f"Difference: {gain:+,} matches ({100 * gain / count:+.2f} percentage points)")

    groups = {
        "MoE": moe,
        "R1 baseline": read_segments("eval_samples_results.csv"),
        "Light expert": read_segments("eval_light_expert_results.csv"),
        "Prefill expert": read_segments("eval_decoder_expert_results.csv"),
    }
    for name, rows in groups.items():
        error = fmean(float(row["min_ade"]) for row in rows.values())
        print(f"{name}: {len(rows):,} segments, mean minADE {error:.6f} m")
    shared = groups["R1 baseline"].keys() & groups["Light expert"].keys() & groups["Prefill expert"].keys()
    print(f"Segments shared by baseline and both single experts: {len(shared):,}")
    print(f"Segments shared by MoE and R1 baseline: {len(moe.keys() & groups['R1 baseline'].keys()):,}")


if __name__ == "__main__":
    main()
