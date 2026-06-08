#!/usr/bin/env python3
"""Run ablation studies described in the paper (gamma sweep, backbone comparison)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from advspoofguard.utils.config import load_config, merge_configs


def parse_args():
  parser = argparse.ArgumentParser(description="Run AdvSpoofGuard ablation experiments")
  parser.add_argument("--study", choices=["gamma", "backbone", "adversarial"], required=True)
  parser.add_argument("--base-config", type=str, default="configs/classifier_mobilenetv2.yaml")
  parser.add_argument("--dry-run", action="store_true")
  return parser.parse_args()


def run_cmd(cmd: list[str], dry_run: bool) -> None:
  print(" ".join(cmd))
  if not dry_run:
    subprocess.run(cmd, check=True)


def main():
  args = parse_args()
  base = load_config(args.base_config)
  results_dir = Path("outputs/ablations") / args.study
  results_dir.mkdir(parents=True, exist_ok=True)

  experiments: list[tuple[str, dict]] = []

  if args.study == "gamma":
    otcfg = load_config("configs/otcyclegan.yaml")
    for gamma in [1, 10, 100, 1000]:
      cfg = merge_configs(otcfg, {
        "output_dir": str(results_dir / f"gamma_{gamma}"),
        "training": {"gamma": gamma},
      })
      cfg_path = results_dir / f"gamma_{gamma}.yaml"
      import yaml
      with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)
      experiments.append((f"gamma={gamma}", {"config": str(cfg_path), "script": "train_otcyclegan.py"}))

  elif args.study == "backbone":
    for backbone in ["mobilenet_v2", "resnet18", "resnet50", "efficientnet_b0", "vit_b_16"]:
      cfg = merge_configs(base, {
        "output_dir": str(results_dir / backbone),
        "model": {"backbone": backbone},
      })
      cfg_path = results_dir / f"{backbone}.yaml"
      import yaml
      with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)
      experiments.append((backbone, {"config": str(cfg_path), "script": "train_classifier.py"}))

  elif args.study == "adversarial":
    for adv, name in [(False, "without_at"), (True, "with_at")]:
      cfg = merge_configs(base, {
        "output_dir": str(results_dir / name),
        "adversarial_training": adv,
      })
      cfg_path = results_dir / f"{name}.yaml"
      import yaml
      with open(cfg_path, "w") as f:
        yaml.dump(cfg, f)
      flag = ["--adversarial"] if adv else []
      experiments.append((name, {"config": str(cfg_path), "script": "train_classifier.py", "flags": flag}))

  manifest = []
  for name, exp in experiments:
    script = exp.get("script", "train_classifier.py")
    cmd = [sys.executable, script, "--config", exp["config"]]
    cmd.extend(exp.get("flags", []))
    run_cmd(cmd, args.dry_run)
    manifest.append({"name": name, "command": cmd})

  with open(results_dir / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)


if __name__ == "__main__":
  main()
