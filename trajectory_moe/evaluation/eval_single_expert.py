"""Evaluate an independently trained light expert on the R1 evaluation manifest."""

import argparse
import logging
from pathlib import Path

from trajectory_moe.evaluation.eval_sample_inference import add_arguments, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser, "eval_light_expert_results.csv")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("./light_expert_checkpoints/checkpoint-8000/light_expert.pt"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    evaluate(args, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
