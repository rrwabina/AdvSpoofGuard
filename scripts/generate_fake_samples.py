"""Generate fake bonafide and fake spoof samples using trained OT-CycleGAN."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from advspoofguard.models.otcyclegan.cycle_gan import OTCycleGAN
from advspoofguard.utils.config import load_config


def parse_args():
  parser = argparse.ArgumentParser(description="Generate OT-CycleGAN adversarial samples")
  parser.add_argument("--config", type=str, required=True)
  parser.add_argument("--checkpoint", type=str, required=True)
  parser.add_argument("--input-dir", type=str, required=True, help="Spoof (A) or bonafide (B) input images")
  parser.add_argument("--output-dir", type=str, required=True)
  parser.add_argument("--direction", choices=["AtoB", "BtoA"], default="AtoB",
                      help="AtoB: spoof->fake bonafide (R_theta). BtoA: bonafide->fake spoof (M_phi)")
  return parser.parse_args()


@torch.no_grad()
def main():
  args = parse_args()
  cfg = load_config(args.config)
  device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

  model_cfg = cfg["model"]
  model = OTCycleGAN(
    n_blocks=model_cfg.get("n_blocks", 9),
    ngf=model_cfg.get("ngf", 64),
    ndf=model_cfg.get("ndf", 64),
  ).to(device)
  ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
  model.load_state_dict(ckpt["model_state_dict"])

  image_size = cfg["data"].get("image_size", 256)
  transform = transforms.Compose(
    [
      transforms.Resize((image_size, image_size)),
      transforms.ToTensor(),
      transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
  )

  input_dir = Path(args.input_dir)
  output_dir = Path(args.output_dir)
  output_dir.mkdir(parents=True, exist_ok=True)

  generator = model.G_A if args.direction == "AtoB" else model.G_B
  generator.eval()

  image_paths = sorted(
    p for p in input_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
  )

  for path in tqdm(image_paths, desc="generating"):
    img = Image.open(path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    fake = generator(tensor)
    fake = fake.squeeze(0).cpu()
    fake = (fake * 0.5 + 0.5).clamp(0, 1)
    out = transforms.ToPILImage()(fake)
    out.save(output_dir / path.name)


if __name__ == "__main__":
  main()
