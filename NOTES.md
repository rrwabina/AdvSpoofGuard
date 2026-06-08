# AdvSpoofGuard Replication — Implementation Notes

This document records what is taken directly from the paper vs. what is inferred from the official notebook repository.

## Paper-confirmed details

| Item | Source | Value used |
|------|--------|------------|
| Classifier backbone (default) | Sec. 3.3.2, Fig. 6 | MobileNetV2 |
| Binary classification | Sec. 2.2, 3.3 | 2 classes: bonafide (0) vs spoof (1) |
| OT-CycleGAN generator | Sec. 3.3.1, Fig. 5 | 9 ResNet blocks, 3 down / 3 up convs, InstanceNorm, ReLU |
| Discriminator | Sec. 3.3.1 | 70×70 PatchGAN |
| GAN objective | Sec. 3.2 | LS-GAN (Least Squares GAN) for Kantorovich potentials φ, ψ |
| Cycle loss weight γ | Eq. (8), Sec. 4.2 | γ = 10 |
| OT-CycleGAN image size | Sec. 4.2 | 256×256 |
| OT-CycleGAN optimizer | Sec. 4.2 | Adam, lr=0.0002, batch=1, 100 epochs + linear decay 100 epochs |
| Classifier optimizer | Sec. 4.2 | Adam, lr=0.001, batch=64, early stopping patience=5 |
| Frame sampling | Sec. 4.2 | 1 random frame per video |
| Adversarial training labels | Sec. 5.2.1 | Fake bonafide **and** fake spoof labeled as attack (spoof=1) |
| Metrics | Sec. 4.3 | APCER, BPCER, ACER, HTER, EER (+ AUC added for completeness) |
| Datasets | Sec. 4.1 | Replay-Attack, Replay-Mobile, OULU-NPU, ROSE-Youtu |

## Implementation assumptions (not fully specified in paper)

1. **Classifier pretrained weights**: The paper says models are trained "from scratch" (Sec. 4.2), but the official `train.ipynb` uses `pretrained=True` for ImageNet initialization. This replication defaults to `pretrained: true` in YAML (matching the official repo) but allows `pretrained: false` for strict paper replication.

2. **OT-CycleGAN training epochs**: Paper states lr schedule over 200 total epochs (100 constant + 100 decay). We use `epochs: 200` with decay starting at epoch 100.

3. **Identity loss**: Standard CycleGAN includes an optional identity loss; the paper does not mention it. **Not implemented** to stay faithful to Eq. (8).

4. **Meta-learning**: The abstract mentions "adversarial meta-training," but the method section describes OT-CycleGAN adversarial sample generation + classifier fine-tuning, not MAML/Reptile-style meta-learning. **We implement the two-stage pipeline** (train OT-CycleGAN → generate fakes → train classifier) as in the official repo.

5. **Synthetic sample mixing**: Official `train_fake.ipynb` concatenates real + synthetic image datasets. We replicate this via `adversarial_training: true` and `data.train_synthetic`.

6. **Cross-dataset / SynthASpoof evaluation**: Requires multiple trained OT-CycleGAN checkpoints and external datasets. Config templates are provided; full reproduction needs dataset downloads.

7. **Configurable backbones**: Paper focuses on MobileNetV2; Sec. 5.2.6 also evaluates ShuffleNetV2 and MobileViTV2. We expose ResNet, EfficientNet, ViT as configurable options for ablation (not all are in the paper's main results).

8. **Wasserstein-1 primal formulation (Eq. 5-6)**: Implemented via the dual CycleGAN + LS-GAN formulation shown in Eq. (7)-(10), following the OT-CycleGAN reference [Sim et al., 2020] cited in the paper.

9. **Replay-Attack directory layout**: Official demo splits attack into `fixed/` and `hand/` subfolders. Configs list both; adjust per dataset.

10. **FID / GMDM**: Implemented in `advspoofguard/metrics/generative_metrics.py` following paper Eq. and official `gmdm.py`. FID uses torchvision Inception-v3 (standard practice; paper cites Heusel et al.).

## Differences from official repository

| Official repo | This replication |
|---------------|------------------|
| Jupyter notebooks | Modular Python package + CLI scripts |
| External pytorch-CycleGAN-and-pix2pix | Self-contained OT-CycleGAN in `advspoofguard/models/otcyclegan/` |
| Hard-coded paths | YAML configuration |
| Manual experiment tracking | CSV/JSONL metric logging + TensorBoard-ready structure |

## Expected workflow

```
1. Prepare CycleGAN folders     → scripts/prepare_cyclegan_data.py
2. Train OT-CycleGAN            → train_otcyclegan.py
3. Generate fake bonafide       → scripts/generate_fake_samples.py --direction AtoB
4. Train classifier (baseline)  → train_classifier.py
5. Train classifier (+ AT)      → train_classifier.py --adversarial
6. Evaluate                     → evaluate.py
7. Ablations                    → scripts/run_ablation.py --study {gamma,backbone,adversarial}
```

## Reproducing paper tables

- **Table 3** (intra-dataset before/after AT): Run steps 4–6 with and without `--adversarial`; compute ASR on fake bonafide.
- **Table 7** (γ ablation): `scripts/run_ablation.py --study gamma`
- **Fig. 12** (complexity): Use different `model.backbone` values; parameter/GFLOP counting not automated (use `torchinfo` externally).
- **Table 8–11** (SOTA comparison): Requires training on each dataset with paper splits; use dataset-specific configs (paths only differ).
