# AdvSpoofGuard Replication

Structured PyTorch replication of:

> **AdvSpoofGuard: Optimal transport driven robust face presentation attack detection system**  
> Siddique et al., *Knowledge-Based Systems* 326 (2025) 113759  
> [Paper](https://www.sciencedirect.com/science/article/pii/S0950705125008056) · [Official repo](https://github.com/tahahasanmasood/AdvSpoofGuard)

## Overview

AdvSpoofGuard combines:

1. **OT-CycleGAN** — generates fake bonafide (`R_θ`: spoof→bonafide) and fake spoof (`M_φ`: bonafide→spoof) via optimal-transport-driven CycleGAN with LS-GAN discriminators.
2. **Face PAD classifier `C_ρ(x)`** — binary live vs spoof detector (default MobileNetV2, configurable backbone).
3. **Adversarial training** — classifier trained on real + synthetic samples (all fakes labeled as attack).

See [NOTES.md](NOTES.md) for paper-confirmed details vs implementation assumptions.

## Installation

```bash
cd AdvSpoofGuard
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Project structure

```
advspoofguard/
  models/          # Classifier + OT-CycleGAN
  data/            # Video/image datasets
  losses/          # Classification + CycleGAN losses
  metrics/         # APCER, BPCER, ACER, EER, AUC, FID, GMDM
  training/        # Trainer and evaluator
  utils/           # Config, seed, checkpoint, logging
configs/           # YAML experiment configs
scripts/           # Data prep, generation, ablations
train_classifier.py
train_otcyclegan.py
evaluate.py
```

## Dataset setup

Place datasets under `data/` (or update YAML paths):

```
data/
  Replay_Attack/
    train/real/
    train/attack/fixed/
    train/attack/hand/
    devel/real/
    devel/attack/...
  Replay_Mobile/ ...
  OULU_NPU/ ...
  ROSE_Youtu/ ...
```

Prepare unpaired CycleGAN images:

```bash
python scripts/prepare_cyclegan_data.py \
  --attack-dir data/Replay_Attack/train/attack \
  --bonafide-dir data/Replay_Attack/train/real \
  --output-dir data/Replay_Attack/cyclegan
```

## Training pipeline

### 1. Train OT-CycleGAN

```bash
python train_otcyclegan.py --config configs/otcyclegan.yaml
```

### 2. Generate adversarial samples

```bash
# Fake bonafide: R_theta(spoof) — used for adversarial training
python scripts/generate_fake_samples.py \
  --config configs/otcyclegan.yaml \
  --checkpoint outputs/otcyclegan/replay_attack/otcyclegan_epoch_200.pth \
  --input-dir data/Replay_Attack/cyclegan/train/A \
  --output-dir data/synthetic/fake_bonafide \
  --direction AtoB
```

### 3. Train classifier

```bash
# Baseline (no adversarial training)
python train_classifier.py --config configs/classifier_mobilenetv2.yaml

# With adversarial training (paper Sec. 5.2.1)
python train_classifier.py --config configs/classifier_mobilenetv2.yaml --adversarial
```

### 4. Evaluate

```bash
python evaluate.py \
  --config configs/classifier_mobilenetv2.yaml \
  --checkpoint outputs/classifier/mobilenetv2/best_model.pth \
  --test-real data/Replay_Attack/test/real \
  --test-attack data/Replay_Attack/test/attack \
  --fake-bonafide data/synthetic/fake_bonafide
```

## Configuration

All hyperparameters are YAML-driven. Key fields:

| Config | Description |
|--------|-------------|
| `model.backbone` | `mobilenet_v2`, `resnet18`, `resnet50`, `efficientnet_b0`, `vit_b_16` |
| `training.gamma` | Cycle consistency weight (OT-CycleGAN, default 10) |
| `adversarial_training` | Include synthetic samples in classifier training |
| `seed` | Reproducibility |

## Ablation studies

```bash
# Cycle consistency γ ∈ {1, 10, 100, 1000} (paper Table 7)
python scripts/run_ablation.py --study gamma --dry-run

# Backbone comparison
python scripts/run_ablation.py --study backbone

# With vs without adversarial training (paper Table 3)
python scripts/run_ablation.py --study adversarial
```

## Metrics logged

Training logs (CSV + JSONL in `outputs/*/logs/`):

- Loss, accuracy
- **APCER**, **BPCER**, **ACER** (ISO/IEC 30107-3)
- **HTER**, **EER**, **AUC**

## Citation

```bibtex
@article{siddique2025advspoofguard,
  title={AdvSpoofGuard: Optimal transport driven robust face presentation attack detection system},
  author={Siddique, Taha Hasan Masood and Khan, Shujaat and Wang, Zeyu and Huang, Kejie},
  journal={Knowledge-Based Systems},
  pages={113759},
  year={2025},
  publisher={Elsevier}
}
```
