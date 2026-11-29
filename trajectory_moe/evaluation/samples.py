"""Shared inputs for per-segment comparisons."""

import argparse
import csv
import hashlib
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"clip_id", "t0_us"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected clip_id,t0_us columns")
        samples = []
        seen = set()
        for line, row in enumerate(rows, start=2):
            try:
                key = ((row["clip_id"] or "").strip(), int(row["t0_us"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: invalid observation time") from exc
            if not key[0] or "/" in key[0] or "\\" in key[0] or key[1] < 0 or key in seen:
                raise ValueError(f"{path}:{line}: invalid clip ID, negative time or duplicate segment")
            samples.append(key)
            seen.add(key)
    if not samples:
        raise ValueError(f"{path}: the manifest is empty")
    return samples


def sample_seed(seed, clip_id, t0_us):
    key = f"{seed}:{clip_id}:{t0_us}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little") & (2**63 - 1)


def initial_noise(model, num_trajectories, seed, device):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((num_trajectories, *model.diffusion.x_dims), generator=generator).to(device)


def add_dataset_arguments(parser, chunk_start, chunk_end):
    parser.add_argument("--data-root", type=Path, help="Root of the local PhysicalAI-AV dataset")
    parser.add_argument("--clip-index", type=Path, help="Defaults to metadata/clip_index.parquet under the data root")
    parser.add_argument("--manifest", type=Path, help="CSV with explicit clip_id,t0_us pairs")
    parser.add_argument("--chunk-start", type=int, default=chunk_start)
    parser.add_argument("--chunk-end", type=int, default=chunk_end)


def select_samples(args, offsets):
    if args.manifest is not None:
        return read_manifest(args.manifest), {}

    import pandas as pd
    from dataset import resolve_clip_index

    clip_index = pd.read_parquet(resolve_clip_index(args.data_root, args.clip_index))
    selected = clip_index.loc[clip_index["clip_is_valid"] & clip_index["chunk"].between(args.chunk_start, args.chunk_end)]
    chunks = selected["chunk"].astype(int).to_dict()
    samples = [(clip_id, t0_us) for clip_id in chunks for t0_us in offsets]
    if not samples:
        raise ValueError("No valid evaluation samples in the selected chunks")
    return samples, chunks
