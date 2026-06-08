#!/usr/bin/env python3
"""Prepare unpaired CycleGAN folder layout from face PAD video datasets.

Official repo uses pytorch-CycleGAN-and-pix2pix layout:
  train/A = spoof (attack), train/B = bonafide (live)
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2


def extract_frame(video_path: Path, image_size: int) -> "cv2.Mat | None":
  cap = cv2.VideoCapture(str(video_path))
  frames = []
  while True:
    ok, frame = cap.read()
    if not ok:
      break
    frames.append(frame)
  cap.release()
  if not frames:
    return None
  frame = random.choice(frames)
  frame = cv2.resize(frame, (image_size, image_size))
  return frame


def collect_videos(root: Path, extensions: tuple[str, ...]) -> list[Path]:
  return sorted(p for p in root.rglob("*") if p.suffix.lower() in extensions and p.is_file())


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--attack-dir", required=True)
  parser.add_argument("--bonafide-dir", required=True)
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--image-size", type=int, default=256)
  parser.add_argument("--max-per-domain", type=int, default=None)
  parser.add_argument("--extensions", nargs="+", default=[".mov", ".avi", ".mp4"])
  args = parser.parse_args()

  out_a = Path(args.output_dir) / "train" / "A"
  out_b = Path(args.output_dir) / "train" / "B"
  out_a.mkdir(parents=True, exist_ok=True)
  out_b.mkdir(parents=True, exist_ok=True)

  exts = tuple(args.extensions)
  attacks = collect_videos(Path(args.attack_dir), exts)
  bonafides = collect_videos(Path(args.bonafide_dir), exts)
  if args.max_per_domain:
    attacks = attacks[: args.max_per_domain]
    bonafides = bonafides[: args.max_per_domain]

  for i, video in enumerate(attacks):
    frame = extract_frame(video, args.image_size)
    if frame is not None:
      cv2.imwrite(str(out_a / f"attack_{i:05d}.png"), frame)

  for i, video in enumerate(bonafides):
    frame = extract_frame(video, args.image_size)
    if frame is not None:
      cv2.imwrite(str(out_b / f"bonafide_{i:05d}.png"), frame)

  print(f"Wrote {len(list(out_a.glob('*.png')))} attack and {len(list(out_b.glob('*.png')))} bonafide images")


if __name__ == "__main__":
  main()
