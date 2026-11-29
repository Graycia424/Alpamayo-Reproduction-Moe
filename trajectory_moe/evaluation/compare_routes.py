"""Select a fixed expert on validation data or compare paired R1 test results."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

PAIR_SETTINGS = ("noise_seed", "num_experts", "num_traj_samples", "inference_steps", "device", "dtype")
KEY_FIELDS = ("clip_id", "t0_us", "seed")


def load_runs(path, mode):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"mode", "expert_id", "status", "min_ade", *KEY_FIELDS, *PAIR_SETTINGS}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected the per-segment R1 evaluation CSV")
        runs = defaultdict(dict)
        for row in reader:
            if row["mode"] != mode:
                raise ValueError(f"{path}: expected mode {mode}, found {row['mode']}")
            key = (row["clip_id"], int(row["t0_us"]), int(row["seed"]))
            expert = int(row["expert_id"]) if row["expert_id"] else None
            group = runs[key]
            if expert in group or (mode != "all" and group):
                raise ValueError(f"{path}: duplicate evaluation at {key}, expert {expert}")
            if row["status"] == "ok":
                error = float(row["min_ade"])
                if not math.isfinite(error) or error < 0:
                    raise ValueError(f"{path}: invalid trajectory error for {key}")
            group[expert] = row
    if not runs:
        raise ValueError(f"{path}: no result rows")
    return runs


def best_fixed_expert(runs):
    totals = defaultdict(float)
    common_segments = 0
    for group in runs.values():
        n = int(next(iter(group.values()))["num_experts"])
        if set(group) != set(range(n)) or any(row["status"] != "ok" for row in group.values()):
            continue
        for expert, row in group.items():
            totals[expert] += float(row["min_ade"])
        common_segments += 1
    if common_segments == 0:
        raise ValueError("No validation segments succeeded with every expert")
    expert = min(totals, key=lambda candidate: (totals[candidate], candidate))
    return expert, common_segments, {key: value / common_segments for key, value in totals.items()}


def build_pairs(top1, fixed, offline=None):
    if top1.keys() != fixed.keys() or (offline is not None and top1.keys() != offline.keys()):
        raise ValueError("Inputs must cover the same segment/seed manifest, including failed rows")
    fixed_ids = {eid for group in fixed.values() for eid in group}
    if len(fixed_ids) != 1 or None in fixed_ids:
        raise ValueError("The fixed-expert file must use one expert throughout")

    paired = []
    for key, top_group in top1.items():
        a = next(iter(top_group.values()))
        b = next(iter(fixed[key].values()))
        experts = offline[key] if offline is not None else {}
        if any(a[field] != row[field] for row in [b, *experts.values()] for field in PAIR_SETTINGS):
            raise ValueError(f"{key}: unmatched decoding settings")
        if a["status"] != "ok" or b["status"] != "ok":
            continue
        report = dict(zip(KEY_FIELDS, key, strict=True))
        report.update(
            gt_cluster=a.get("gt_cluster"), top1_expert=a["expert_id"], fixed_expert=b["expert_id"],
            top1_min_ade=float(a["min_ade"]), fixed_min_ade=float(b["min_ade"]),
            delta_min_ade=float(a["min_ade"]) - float(b["min_ade"]),
            top1_total_s=a.get("total_s"), fixed_total_s=b.get("total_s"),
            timed=a.get("warmup", "").lower() == "false" and b.get("warmup", "").lower() == "false",
        )
        if set(experts) == set(range(int(a["num_experts"]))) and all(
            row["status"] == "ok" for row in experts.values()
        ):
            scores = {eid: float(row["min_ade"]) for eid, row in experts.items()}
            oracle = min(scores.values())
            label = int(a["gt_cluster"]) if a.get("gt_cluster") else None
            report.update(
                all_expert_min_ades=json.dumps(scores),
                oracle_experts=json.dumps([eid for eid, score in scores.items() if score == oracle]),
                oracle_min_ade=oracle, gt_expert_min_ade=scores.get(label),
                top1_minus_oracle=report["top1_min_ade"] - oracle,
                gt_minus_oracle=scores[label] - oracle if label in scores else None,
            )
        paired.append(report)
    if not paired:
        raise ValueError("No segments succeeded in both online modes")
    return paired


def summarize(pairs, requested, bootstrap_seed):
    import numpy as np

    delta = np.array([row["delta_min_ade"] for row in pairs])
    by_clip = defaultdict(list)
    by_cluster = defaultdict(list)
    for row in pairs:
        by_clip[row["clip_id"]].append(row["delta_min_ade"])
        by_cluster[row["gt_cluster"] or "unlabeled"].append(row["delta_min_ade"])

    sums = np.array([sum(group) for group in by_clip.values()])
    counts = np.array([len(group) for group in by_clip.values()])
    rng = np.random.default_rng(bootstrap_seed)
    means = []
    for _ in range(1000):
        selected = rng.integers(len(counts), size=len(counts))
        means.append(sums[selected].sum() / counts[selected].sum())
    report = {
        "requested_segment_seeds": requested,
        "paired_successes": len(pairs),
        "offline_complete": sum("oracle_min_ade" in row for row in pairs),
        "mean_top1_minus_fixed_m": float(delta.mean()),
        "ci95_clustered_by_clip_m": np.quantile(means, [0.025, 0.975]).tolist(),
        "improved": int((delta < 0).sum()),
        "worsened": int((delta > 0).sum()),
        "tied": int((delta == 0).sum()),
        "per_cluster": {
            label: {"count": len(values), "mean_top1_minus_fixed_m": float(np.mean(values))}
            for label, values in by_cluster.items()
        },
    }
    timing = [row for row in pairs if row["timed"]]
    if timing:
        report["timed_pairs"] = len(timing)
        report["latency_s"] = {
            mode: dict(zip(("p50", "p95"), np.quantile([float(row[f"{mode}_total_s"]) for row in timing],
                                                       [0.50, 0.95]).tolist(), strict=True))
            for mode in ("top1", "fixed")
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    select = subparsers.add_parser("select-fixed", help="Use an independent validation --mode all CSV")
    select.add_argument("validation", type=Path)
    compare = subparsers.add_parser("compare", help="Pair online Top-1 and fixed-expert test results")
    compare.add_argument("--top1", type=Path, required=True)
    compare.add_argument("--fixed", type=Path, required=True)
    compare.add_argument("--all-experts", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "select-fixed":
        runs = load_runs(args.validation, "all")
        expert, count, errors = best_fixed_expert(runs)
        print(json.dumps({"fixed_expert": expert, "common_successes": count,
                          "requested": len(runs), "mean_min_ade_m": errors}, indent=2))
        return

    top1 = load_runs(args.top1, "top1")
    fixed = load_runs(args.fixed, "fixed")
    offline = load_runs(args.all_experts, "all") if args.all_experts else None
    pairs = build_pairs(top1, fixed, offline)
    fields = list(dict.fromkeys(field for pair in pairs for field in pair))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pairs)
    print(json.dumps(summarize(pairs, len(top1), args.bootstrap_seed), indent=2))


if __name__ == "__main__":
    main()
