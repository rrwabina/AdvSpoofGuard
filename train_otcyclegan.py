#!/usr/bin/env python3
"""Train OT-CycleGAN adversarial sample generator."""

from __future__ import annotations

import argparse

from advspoofguard.training.otcyclegan_trainer import OTCycleGANTrainer
from advspoofguard.utils.config import load_config


def parse_args():
  parser = argparse.ArgumentParser(description="Train OT-CycleGAN")
  parser.add_argument("--config", type=str, default="configs/otcyclegan.yaml")
  parser.add_argument("--output-dir", type=str, default=None)
  return parser.parse_args()


def main():
  args = parse_args()
  cfg = load_config(args.config)
  if args.output_dir:
    cfg["output_dir"] = args.output_dir
  trainer = OTCycleGANTrainer(cfg)
  trainer.train()


if __name__ == "__main__":
  main()
