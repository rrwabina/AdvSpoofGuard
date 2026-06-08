#!/usr/bin/env python3
"""Train face PAD classifier (with or without adversarial training)."""

from __future__ import annotations

import argparse

from advspoofguard.training.classifier_trainer import ClassifierTrainer
from advspoofguard.utils.config import load_config, merge_configs


def parse_args():
  parser = argparse.ArgumentParser(description="Train AdvSpoofGuard face PAD classifier")
  parser.add_argument("--config", type=str, default="configs/classifier_mobilenetv2.yaml")
  parser.add_argument("--adversarial", action="store_true", help="Include synthetic OT-CycleGAN samples")
  parser.add_argument("--output-dir", type=str, default=None)
  return parser.parse_args()


def main():
  args = parse_args()
  cfg = load_config(args.config)
  if args.adversarial:
    cfg["adversarial_training"] = True
  if args.output_dir:
    cfg["output_dir"] = args.output_dir
  trainer = ClassifierTrainer(cfg)
  trainer.train()


if __name__ == "__main__":
  main()
