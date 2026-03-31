# NetRandAugment

Implementation of the paper **"Enhancing Website Fingerprinting through Combined Data Augmentation Strategies"**.

NetRandAugment is a data augmentation framework for **Website Fingerprinting (WF)** over Tor traffic. The project extends classical WF augmentations to **timing-aware traffic representations**, introduces **three new transformations**, and supports both **end-to-end training** and **contrastive pretraining + fine-tuning** pipelines for several representative WF classifiers.

## Overview

Recent WF studies increasingly target realistic scenarios such as few-shot learning, distribution shift, defended traffic, and heterogeneous browsing conditions. However, existing augmentation methods are often tightly coupled to specific input representations and therefore difficult to compare or combine in a systematic way.

This project addresses that gap by:

- extending existing WF augmentations from direction-only traces to **timing-aware representations**;
- introducing a **RandAugment-style combined transformation policy** for WF;
- supporting contrastive pretraining for timing-aware classifiers;
- aligning the released code with the datasets used in the paper, including **homepage**, **pretrain**, **subpage**, **cached**, and **background** traces.

## Main Features

### 1. NetRandAugment for Website Fingerprinting
The repository implements a combined transformation policy inspired by RandAugment. Instead of applying a single fixed augmentation, the framework samples multiple transformations and their magnitudes to increase training diversity in a classifier-agnostic way.

### 2. Timing-aware augmentation support
Many previous WF augmentations were designed only for packet-direction sequences. This codebase extends them to classifiers that use both **direction** and **timing** information.

### 3. Three additional transformations
In addition to adapted classical transformations, this project implements three new augmentation strategies proposed in the paper:

- `add_overlapping_segment`
- `replace_peer_bursts`
- `generate_linear_interpolation`

### 4. Contrastive learning pipelines
The repository supports SimCLR-style pretraining and downstream fine-tuning for multiple backbones, including timing-aware variants such as **RFCLR** and **LBCLR**.

### 5. Multiple evaluation settings
The code is organized to support:

- standard closed-world evaluation;
- augmented closed-world evaluation;
- contrastive pretraining and fine-tuning;
- open-world evaluation;
- experiments on datasets with subpages and cached traces.

## Repository Structure

```text
NetRandAugment
├── DF
│   ├── checkpoints
│   ├── models
│   │   ├── DF.py
│   │   └── NetCLR.py
│   ├── results
│   ├── aug_closed_world.py
│   ├── closed_world.py
│   ├── CLR_closed_world.py
│   ├── CLR_open_world.py
│   ├── CLR_pretrain.py
│   └── data_utils.py
├── Laserbeak
│   ├── checkpoints
│   ├── configs
│   │   ├── ablations
│   │   │   ├── cvt-multi.json
│   │   │   ├── cvt.json
│   │   │   ├── hyperparams-multi.json
│   │   │   ├── hyperparams.json
│   │   │   ├── residuals-multi.json
│   │   │   └── residuals.json
│   │   └── laserbeak.json
│   ├── results
│   ├── src
│   │   ├── cls_cvt.py
│   │   ├── data_utils.py
│   │   ├── layers.py
│   │   ├── LBCLR.py
│   │   ├── mixers.py
│   │   ├── processor.py
│   │   └── transdfnet.py
│   ├── aug_closed_world.py
│   ├── closed_world.py
│   ├── CLR_closed_world.py
│   ├── CLR_open_world.py
│   └── CLR_pretrain.py
├── RF
│   ├── checkpoints
│   ├── models
│   │   ├── RF.py
│   │   └── RFCLR.py
│   ├── results
│   ├── aug_closed_world.py
│   ├── closed_world.py
│   ├── CLR_closed_world.py
│   ├── CLR_open_world.py
│   ├── CLR_pretrain.py
│   └── data_utils.py
├── augmentor.py
├── augmentor_configs.py
├── Generate_out_bursts.py
├── load_utils.py
├── trans_utils.py
└── Transformations.py
```

## What Each Part Does

### Shared modules
- `Transformations.py`: implementation of WF augmentation operators.
- `augmentor.py`: transformation composition logic and online augmentation pipeline.
- `augmentor_configs.py`: augmentation-related hyperparameter settings.
- `trans_utils.py`: shared utilities for trace manipulation and transformation helpers.
- `load_utils.py`: common data loading utilities.
- `Generate_out_bursts.py`: precomputes the outgoing burst pool required by `insert_outgoing_bursts`.

### Model-specific directories
Each backbone directory (`DF/`, `RF/`, `Laserbeak/`) contains:

- baseline training/evaluation scripts;
- online augmentation training scripts;
- contrastive pretraining scripts;
- downstream fine-tuning and test scripts;
- checkpoints and result folders.

## Supported Backbones

This repository currently supports the following WF classifiers:

- **[DF](https://github.com/deep-fingerprinting/df)**: Deep Fingerprinting (ACM CCS 2018)
- **[RF](https://github.com/robust-fingerprinting/RF)**: Robust Fingerprinting (USENIX Security 23)
- **[Laserbeak](https://github.com/notem/Laserbeak-WF-Classifier)**: Laserbeak (TIFS 2024)

It also includes contrastive-learning variants and related pipelines:

- **[NetCLR](https://github.com/SPIN-UMass/Realistic-Website-Fingerprinting-By-Augmenting-Network-Traces)** (ACM CCS 2023)
- **RFCLR**
- **LBCLR**

## Environment

This project is implemented in **Python** and primarily relies on **PyTorch** for model training.

Recommended environment:

- Linux or WSL-based environment
- Python 3.8+
- PyTorch
- CUDA-enabled GPU for training

For dataset collection rather than model training, the original paper used:

- Tor Browser automation via `tor-browser-selenium`
- Docker
- `tcpdump`

If you only want to reproduce the experiments using the released datasets, you do **not** need to recollect traffic.

## Dataset

The code is designed to work with the datasets released for the paper.

### Dataset download
Please place the dataset archives under a unified dataset root, for example:

```text
/path/to/NRA_datasets
```

The public dataset release is available through the project data repository:

- **Figshare DOI**: https://doi.org/10.6084/m9.figshare.31522807

### Dataset groups
The released datasets are organized by experimental stage:

- `pretrain`: used for contrastive pretraining;
- `homepage`: used for fine-tuning and testing;
- `homepage cached`: homepage traces with cache reuse;
- `subpages_part_A` / `subpages_part_B`: traces from multiple subpages under the same domain;
- `subpages cached`: cached subpage traces;
- `background`: approximately 600,000 unmonitored traces for open-world evaluation.

## Data Preparation

Before running experiments, make sure the dataset root used in the code points to your local dataset directory.

A typical preparation workflow is:

1. Download and extract the datasets.
2. Place all extracted folders under a unified path such as `/path/to/NRA_datasets`.
3. Run `Generate_out_bursts.py` once to create the outgoing burst pool required by the `insert_outgoing_bursts` transformation.

```bash
python Generate_out_bursts.py
```

## Running Experiments

> **Important:** Please finish the required pretraining step before running the corresponding contrastive fine-tuning scripts.

### 1. Baseline closed-world training and testing
Run the following script under a specific backbone directory:

```bash
python DF/closed_world.py
python RF/closed_world.py
python Laserbeak/closed_world.py
```

### 2. Online augmentation closed-world training and testing

```bash
python DF/aug_closed_world.py
python RF/aug_closed_world.py
python Laserbeak/aug_closed_world.py
```

### 3. Contrastive pretraining

```bash
python DF/CLR_pretrain.py
python RF/CLR_pretrain.py
python Laserbeak/CLR_pretrain.py
```

### 4. Contrastive fine-tuning and closed-world evaluation

```bash
python DF/CLR_closed_world.py
python RF/CLR_closed_world.py
python Laserbeak/CLR_closed_world.py
```

### 5. Contrastive fine-tuning and open-world evaluation

```bash
python DF/CLR_open_world.py
python RF/CLR_open_world.py
python Laserbeak/CLR_open_world.py
```

## Recommended Execution Logic

The intended end-to-end workflow of the project is:

```text
1. Prepare datasets under a unified local path.
2. Run Generate_out_bursts.py.
3. Choose a backbone: DF / RF / Laserbeak.
4. Run one of the following experimental branches:
   - baseline closed-world evaluation;
   - online augmentation closed-world evaluation;
   - contrastive pretraining -> fine-tuning -> testing.
5. Check saved checkpoints and result files in the corresponding subdirectories.
```

## Mapping Between Scripts and Experimental Roles

| Script | Purpose |
|---|---|
| `closed_world.py` | Baseline model training/testing without data augmentation |
| `aug_closed_world.py` | Closed-world training/testing with online augmentation |
| `CLR_pretrain.py` | Contrastive pretraining on the pretraining dataset |
| `CLR_closed_world.py` | Fine-tuning and evaluation in the closed-world setting |
| `CLR_open_world.py` | Fine-tuning and evaluation in the open-world setting |

## Reproducibility Notes

- The repository separates **pretraining**, **fine-tuning**, and **evaluation** stages for clarity.
- `checkpoints/` stores intermediate and final model weights.
- `results/` stores evaluation outputs.
- Different backbones have their own data utilities and model definitions.
- Some augmentation operators rely on pre-generated auxiliary data, so `Generate_out_bursts.py` should be executed before running augmentation-related experiments.

## Note on the Original NetAugment Setting

Because the transformations that constitute the NetAugment policy have been modified in this project, the implementation released here should not be treated as a drop-in reproduction of the original NetAugment setting. If you would like to evaluate the performance of **NetCLR under the original NetAugment augmentation policy**, we recommend using the code released in the **Website Fingerprinting Library**:

- https://github.com/Xinhao-Deng/Website-Fingerprinting-Library

## Citation

If you find this repository useful, please cite:

```bibtex
@article{jin2026netrandaugment,
  title   = {Enhancing Website Fingerprinting through Combined Data Augmentation Strategies},
  author  = {Jin, Zhaoxin and Lu, Tianbo and Chen, Hanrui and Yu, Fangyi},
  journal = {Computers \& Security},
  year    = {2026}
}
```

## Acknowledgment

This repository is released to improve transparency and reproducibility for research on website fingerprinting, data augmentation, and contrastive learning in Tor traffic analysis.
