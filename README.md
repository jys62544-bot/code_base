# PM-MTL: Polar-Mixup Meta-Transfer Learning for Few-Shot Automatic Modulation Recognition

> **Paper:** *Polar-Mixup Meta-Transfer Learning for Few-Shot Automatic Modulation Recognition*
> Jianyu Sun, Zhengshuai Wang, Decan Zhao, and Wensheng Lin
> School of Electronics and Information, Northwestern Polytechnical University, Xi'an, China

---

## Overview

PM-MTL is a lightweight framework for **few-shot automatic modulation recognition (AMR)**, designed for cognitive radio and spectrum monitoring in next-generation wireless systems. It addresses two key limitations of prior work:

1. **I/Q-unaware Mixup**: Standard Manifold Mixup interpolates in Euclidean space, which entangles amplitude and phase of complex-valued I/Q signals and produces physically implausible virtual samples.
2. **Fixed-scale convolutions**: Single-kernel convolutions cannot capture discriminative temporal patterns across different modulation formats.

### Key Contributions

- **Pseudo-Complex Convolution (PCC)**: Treats I/Q data as complex-valued signals using a coupled real/imaginary convolution, enabling channel-wise polar decomposition.
- **Polar Mixup**: Performs stable interpolation in the polar domain (amplitude + phase separately), achieving 65% reduction in energy loss compared to Cartesian Manifold Mixup.
- **Gated Multi-Scale Dilated Module (GMSD)**: Captures multi-resolution temporal features via parallel dilated convolutions with a dynamic gating mechanism.
- **Meta-Transfer Learning (MTL)**: Pre-trains on source modulations, then meta-transfers via channel-wise scaling/shifting (SS) parameters to few-shot episodes of unseen modulations.

### Results on RadioML2018.01A

| Method | Trainable Params | 5w1s Avg | 5w5s Avg |
|--------|-----------------|----------|----------|
| FUTUREs (baseline) | 0.53M | 74.97% | 78.16% |
| ResNet | 1.62M | 73.05% | 76.53% |
| CvT | 4.75M | 71.43% | 74.21% |
| **PM-MTL (ours)** | **0.47M** | **80.33%** | **82.22%** |

PM-MTL outperforms the state-of-the-art FUTUREs baseline by **+4.71%** average accuracy with fewer trainable parameters.

---

## Architecture

```
Raw I/Q (2×1024)
     │
     ▼
Pseudo-Complex Conv1d (PCC stem)
     │  polar decomposition → Polar Mixup injection
     ▼
MobileNetV3-Small Bottleneck Blocks (×N)
     │  Manifold Mixup injection (layers 1–3)
     ▼
Gated Multi-Scale Dilated Module (GMSD)
     │  parallel dilated convolutions + dynamic gating
     ▼
Lightweight Self-Attention
     │
     ▼
Feature Embedding → Meta-Transfer Classification Head
```

---

## Requirements

```
torch
torchvision
numpy
h5py
tensorboardX
tqdm
poutyne
```

Install dependencies:

```bash
pip install torch torchvision numpy h5py tensorboardX tqdm poutyne
```

---

## Dataset

This project uses two datasets:

- **RadioML2016.10a** (`RML2016.10a_dict.pkl`) — for pre-training and meta-training (source classes)
- **RadioML2018.01A** (`GOLD_XYZ_OSC.0001_1024.hdf5`) — for meta-evaluation (unseen modulations)

Place dataset files under `mnt/MTL/`:

```
mnt/
└── MTL/
    ├── RML2016.10a_dict.pkl
    └── 2018.01/
        └── GOLD_XYZ_OSC.0001_1024.hdf5
```

### Class Partitions (RadioML2018.01A)

| Partition | Description |
|-----------|-------------|
| A | Random 24-class split |
| B | Lower-order → higher-order generalization |
| C | Extends B with OFDM and OTFS (next-gen waveforms) |

---

## Usage

### Phase 1: Pre-Training

Train the MobileNetV3-Small backbone on source modulation classes:

```bash
python main.py --phase pre_train \
    --pre_max_epoch 20 \
    --pre_batch_size 256 \
    --pre_lr 0.03 \
    --pre_gamma 0.2 \
    --pre_step_size 10
```

### Phase 2: Meta-Training

Fine-tune the SS (scaling/shifting) parameters on episodic few-shot tasks:

```bash
python main.py --phase meta_train \
    --shot 1 \
    --way 5 \
    --train_query 15 \
    --max_epoch 35 \
    --num_batch 100 \
    --meta_lr1 0.0001 \
    --meta_lr2 0.001 \
    --base_lr 0.01 \
    --update_step 50 \
    --mixup_alpha 0.2 \
    --polar_mixup_alpha 0.2 \
    --meta_label exp1
```

### Phase 3: Meta-Evaluation

Evaluate on unseen modulations:

```bash
python main.py --phase meta_eval \
    --shot 1 \
    --way 5 \
    --val_query 15 \
    --meta_label exp1
```

To load specific weights:

```bash
python main.py --phase meta_eval \
    --eval_weights /path/to/max_acc.pth \
    --shot 1 --way 5
```

---

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--phase` | `meta_eval` | `pre_train` / `meta_train` / `meta_eval` |
| `--shot` | `1` | Support samples per class |
| `--way` | `5` | Number of classes per episode |
| `--train_query` | `15` | Query samples per class (train) |
| `--mixup_alpha` | `0.2` | Beta distribution parameter for Manifold Mixup (0 = disabled) |
| `--polar_mixup_alpha` | `0.2` | Beta distribution parameter for Polar Mixup (0 = disabled) |
| `--update_step` | `50` | Inner loop gradient steps |
| `--meta_lr1` | `0.0001` | Learning rate for SS weights |
| `--meta_lr2` | `0.001` | Learning rate for FC weights |
| `--gpu` | `0` | GPU device id |

---

## Project Structure

```
.
├── main.py               # Entry point: argument parsing and phase dispatch
├── pre.py                # Pre-training trainer
├── meta.py               # Meta-training and meta-evaluation trainer
├── mtl.py                # MtlLearner (outer loop) and BaseLearner (inner loop)
├── mobilenet_mtl.py      # MobileNetV3-Small backbone with PCC, GMSD, Polar Mixup
├── conv2d_mtl.py         # Meta-Transfer conv layers (SS weight parameters)
├── dataload.py           # RadioML2016 dataset and CategoriesSampler
├── dataload_2018.py      # RadioML2018 dataset loader
├── utls.py               # Utility functions (Averager, Timer, metrics, etc.)
├── getgpu.py             # GPU selector
├── vis/
│   └── compare_mixup_energy.py  # Energy retention analysis visualization
└── logs/                 # Training logs and checkpoints (auto-created)
    ├── pre/              # Pre-training checkpoints
    └── nmeta/            # Meta-training checkpoints
```

---

## Logs and Checkpoints

Training logs and model checkpoints are saved under `./logs/`:

- `logs/pre/<config>/max_acc.pth` — best pre-training checkpoint
- `logs/nmeta/<config>/max_acc.pth` — best meta-training checkpoint
- `logs/nmeta/<config>/trlog` — training log (loss/acc per epoch)

TensorBoard logs are written alongside checkpoints and can be viewed with:

```bash
tensorboard --logdir ./logs
```

---

## Citation

If you use this code, please cite:

```bibtex
@article{sun2025pmmtl,
  title     = {Polar-Mixup Meta-Transfer Learning for Few-Shot Automatic Modulation Recognition},
  author    = {Sun, Jianyu and Wang, Zhengshuai and Zhao, Decan and Lin, Wensheng},
  journal   = {},
  year      = {2025},
  note      = {Northwestern Polytechnical University}
}
```

---

## Acknowledgements

This work builds upon the Meta-Transfer Learning (MTL) framework and the FUTUREs baseline for few-shot AMR. Dataset: [DeepSig RadioML2018.01A](https://www.deepsig.ai/datasets).
