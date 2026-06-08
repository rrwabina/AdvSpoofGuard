#!/usr/bin/env python3
"""Evaluate trained face PAD classifier."""

from __future__ import annotations

import argparse
import json

from advspoofguard.training.evaluator import ClassifierEvaluator
from advspoofguard.utils.config import load_config


def parse_args():
  parser = argparse.ArgumentParser(description="Evaluate AdvSpoofGuard classifier")
  parser.add_argument("--config", type=str, required=True)
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--test-real", nargs="+", required=True)
  parser.add_argument("--test-attack", nargs="+", required=True)
  parser.add_argument("--fake-bonafide", nargs="+", default=None, help="Paths for ASR evaluation")
  return parser.parse_args()


def main():
  args = parse_args()
  cfg = load_config(args.config)
  evaluator = ClassifierEvaluator(cfg, args.checkpoint)
  metrics = evaluator.evaluate_paths(args.test_real, args.test_attack)
  print(json.dumps(metrics, indent=2))

  if args.fake_bonafide:
    asr = evaluator.evaluate_fake_bonafide_asr(args.fake_bonafide)
    print(f"Attack Success Rate (ASR): {asr * 100:.2f}%")
    metrics["asr"] = asr

  out_path = cfg.get("eval_output", "eval_results.json")
  with open(out_path, "w") as f:
    json.dump(metrics, f, indent=2)


if __name__ == "__main__":
  main()
