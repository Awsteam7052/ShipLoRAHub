# ShipLoraHub: Gradient-Free Dynamic LoRA Composition for Few-Shot Vessel Generation via Retrieve-then-Compose Pipeline

[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LoRA%20Weights-yellow)](https://huggingface.co/Awsteam7052/ShipLoraHub_Gradient-Free_Dynamic_LoRA_Composition_for_Few-Shot_Vessel_Generation)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-FG--MV20%20Dataset-blue)](https://huggingface.co/datasets/Awsteam7052/FG-MV20)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

---

## Overview

**ShipLoraHub** is a gradient-free, modular LoRA composition framework for few-shot fine-grained maritime vessel image generation built on **Stable Diffusion XL (SDXL)**.

In maritime and naval domains, high-resolution paired image-text data for specialized vessels (e.g., *Dredgers*, *Rescue Vessels*, *Offshore Support Vessels*) and composite vessel designs (e.g., *Passenger Ferries*) are extremely scarce. Zero-shot base diffusion models lack domain-specific hull and superstructure priors, uniform LoRA merging suffers from severe parameter interference, and few-shot gradient fine-tuning requires high compute while risking overfitting to limited support views.

To address these challenges, **ShipLoraHub** decouples expert selection from continuous weight optimization via a two-stage **Retrieve-then-Compose** pipeline:

1. **Stage 1 — Retrieve (Few-Shot Deterministic LoRA Retrieval):**
   Given $K=5$ support image-text pairs of an unseen target vessel class, each candidate expert in the held-out LoRA bank ($\mathcal{M}_{-k}$, 19 experts) is scored using a deterministic denoising proxy MSE loss over $N_t = 16$ evenly spaced diffusion timesteps in $[150, 850]$ at a calibrated weak probe scale $\gamma = 0.2$ (with fixed noise seeds and CFG disabled). The Top-$M$ ($M=3$) most relevant experts are selected while the remaining experts stay disabled.
2. **Stage 2 — Compose (Low-Dimensional CMA-ES Weight Optimization):**
   Instead of black-box optimization in the full 19-dimensional space (which collapses toward the base model), **CMA-ES** optimizes continuous mixing weights $\mathbf{w} \in [0, 1.5]^M$ exclusively within the $M$-dimensional subspace of the retrieved experts using a pure denoising MSE objective (population size $\lambda = 8$, 20 generations, 160 evaluations, champion-first initialization). A deterministic gate verifies that the composed solution improves over both the base model ($\mathbf{w} = \mathbf{0}$) and the Top-1 single expert; otherwise, the fold safely falls back to Top-1 retrieval.

All methods are rigorously evaluated under a **20-Fold Leave-One-Out Cross-Validation (LOOCV)** protocol across 20 fine-grained maritime vessel classes derived from **FG-MV20**, eliminating cherry-picking bias.

---

## Key Highlights

- **Gradient-Free Adaptation:** No backpropagation through SDXL UNet weights; operates purely via forward denoising passes with low VRAM footprint.
- **Retrieve-then-Compose Decoupling:** Compresses the black-box search space from 19D to $M=3$, preventing premature collapse to the base model.
- **Strict 20-Fold LOOCV Protocol:** Every vessel class is evaluated as an unseen target with its own expert LoRA strictly disabled and strict data isolation between support, test prompts, and ground-truth evaluation sets.
- **Open-Source Dataset & Expert Bank:** Backed by the **FG-MV20** multi-level semantic vessel dataset (8,359 medium-to-close-range images, 4 supercategories, 20 fine-grained classes) and 20 unified SDXL LoRA experts (Rank 64 / Alpha 32).

---

## Pre-trained Weights & Dataset

| Resource | Description | Link |
| :--- | :--- | :--- |
| **ShipLoraHub LoRA Expert Bank** | 20 pre-trained SDXL UNet LoRA experts (`Rank=64, Alpha=32`, `.safetensors`) & `manifest.json` | [Hugging Face Models](https://huggingface.co/Awsteam7052/ShipLoraHub_Gradient-Free_Dynamic_LoRA_Composition_for_Few-Shot_Vessel_Generation) |
| **FG-MV20 Dataset** | 8,359 medium-to-close-range vessel images across 20 fine-grained classes with 3-level RAG semantic annotations | [Hugging Face Datasets](https://huggingface.co/datasets/Awsteam7052/FG-MV20) |
| **Base Diffusion Model** | `stabilityai/stable-diffusion-xl-base-1.0` (Diffusers format) | [Hugging Face SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) |

### 20-Class Vessel Taxonomy & LoRA Expert Bank

| # | Class Name | Supercategory | FG-MV20 Images | LoRA Checkpoint | Representative Structural Features |
| :---: | :--- | :--- | :---: | :--- | :--- |
| 1 | `AircraftCarriers` | Military | 531 | `AircraftCarriers-000015.safetensors` | Full-length flight deck, island superstructure, arresting gear |
| 2 | `Destroyers` | Military | 359 | `Destroyers-000019.safetensors` | Stealth-shaped bridge, VLS cells, phased-array radar mast |
| 3 | `Frigates` | Military | 374 | `Frigates-000020.safetensors` | Compact warship hull, integrated enclosed mast, bow gun |
| 4 | `Submarines` | Military | 397 | `Submarines-000020.safetensors` | Teardrop pressure hull, conning tower (sail), stern rudders |
| 5 | `PatrolBoats` | Military | 378 | `PatrolBoats-000019.safetensors` | Deep-V planing hull, compact wheelhouse, high-speed lines |
| 6 | `ContainerShips` | Commercial | 516 | `ContainerShips-000019.safetensors` | Multi-tier container stacks, cell guides, aft bridge |
| 7 | `BulkCarriers` | Commercial | 446 | `BulkCarriers-000015.safetensors` | Wide flat deck, continuous cargo hatches, deck cranes |
| 8 | `OilTankers` | Commercial | 333 | `OilTankers-000018.safetensors` | Longitudinal deck piping manifolds, catwalk, aft engine room |
| 9 | `CarCarriers` | Commercial | 427 | `CarCarriers-000016.safetensors` | Box-like high freeboard superstructure, stern/side Ro-Ro ramps |
| 10 | `CruiseShips` | Commercial | 492 | `CruiseShips-000020.safetensors` | Multi-tier balcony cabins, lifeboat decks, streamlined superstructure |
| 11 | `PassengerFerry` | Commercial | 476 | `PassengerFerry-000015.safetensors` | Through-deck vehicle lanes, passenger lounges, Ro-Ro ramps |
| 12 | `Dredgers` | Specialized | 350 | `Dredgers-000018.safetensors` | Cutter ladder/boom, slurry piping, spud poles, gantry cranes |
| 13 | `OffshoreSupportVessels` | Specialized | 382 | `OffshoreSupportVessels-000016.safetensors` | Tall forward bridge, wide open aft working deck, DP antennas |
| 14 | `ResearchVessels` | Specialized | 395 | `ResearchVessels-000011.safetensors` | Large stern A-frame gantry, laboratory cabins, helipad, cranes |
| 15 | `RescueVessels` | Specialized | 415 | `RescueVessels-000012.safetensors` | High-visibility SAR livery, heavy towing winches, rescue davits |
| 16 | `PilotBoats` | Specialized | 342 | `PilotBoats-000011.safetensors` | Heavy perimeter rubber fendering, roof `PILOT` signage, boarding rails |
| 17 | `Tugboats` | Specialized | 413 | `Tugboats-000018.safetensors` | Compact wide-beam hull, thick bow tire fenders, towing bitts |
| 18 | `FishingVessels` | Fishing & Leisure | 334 | `FishingVessels-000008.safetensors` | Stern trawl ramp/gallows, net winches, deck floodlight rigging |
| 19 | `Sailboats` | Fishing & Leisure | 529 | `Sailboats-000014.safetensors` | Tall slender mast, mainsail/jib sails, standing/running rigging |
| 20 | `RecreationalBoats` | Fishing & Leisure | 470 | `RecreationalBoats-000009.safetensors` | Streamlined fiberglass hull, flybridge, sun deck, panoramic windows |

---

## Repository Structure

```text
ShipLoRAHub/
├── B1/                                      # Baseline 1: Zero-Shot Base SDXL
│   ├── src/b1_sdxl_zeroshot_promptfile_inference.py
│   └── tools/
├── B2/                                      # Baseline 2: Target LoRA (Supervised Upper Bound)
│   ├── src/b2_sdxl_lora_expert_inference.py
│   └── tools/
├── B3/                                      # Baseline 3: Uniform LoRA Merging (19-expert LOOCV)
│   ├── src/sdxl_kfold_lora_inference.py
│   └── tools/
├── B4/                                      # Baseline 4: Top-1 LoRA Retrieval + Sensitivity Grid
│   ├── src/
│   │   ├── Phase-1/                         # Deterministic denoising retrieval & 2D grid search
│   │   │   ├── config.yaml
│   │   │   ├── run_phase1.py
│   │   │   └── b4_phase1/
│   │   └── Phase-2/                         # SDXL inference with retrieved Top-1 expert
│   │       └── run_phase2.py
│   └── tools/
├── B5/                                      # Baseline 5: 5-Shot Few-Shot Gradient Fine-Tuning
│   ├── src/
│   │   ├── Phase-1/                         # 150-step AdamW UNet LoRA training (Rank=64, Alpha=32)
│   │   │   ├── config.yaml
│   │   │   ├── run_phase1.py
│   │   │   └── b5_phase1/
│   │   └── Phase-2/                         # SDXL inference with fine-tuned LoRA
│   │       └── run_phase2.py
│   ├── train_report.md
│   └── tools/
├── B6/                                      # Ours: ShipLoraHub (Retrieve-then-Compose + CMA-ES)
│   ├── src/
│   │   ├── Phase-1/                         # Top-M retrieval + CMA-ES weight search -> weights.json
│   │   │   ├── config.yaml
│   │   │   ├── run_phase1.py
│   │   │   ├── run_pilot3.py
│   │   │   ├── run_calibrate.py
│   │   │   └── b6_phase1/
│   │   └── Phase-2/                         # Composed LoRA SDXL inference
│   │       ├── config.yaml
│   │       └── run_phase2.py
│   ├── tableA1_per_fold_full.csv            # Full 20-fold LOOCV evaluation metrics (B1-B6)
│   └── tools/
└── Tools/                                   # Dataset & prompt preparation utilities
    ├── 01-copy_image_text_pairs.py
    ├── 02-copy_few_shot.py
    ├── 03-clear_ship_folders.py
    ├── 04-collect_prompts.py
    ├── 05-fix_txt_text.py
    └── 06-batch_rename_fewshot.py
```

---

## Installation

### Requirements

- **OS:** Linux or Windows
- **GPU:** NVIDIA GPU with CUDA Compute Capability $\ge 7.5$ (24 GB VRAM recommended, e.g., RTX 4090)
- **Python:** 3.10+ (tested on Python 3.12)

### Environment Setup

```bash
conda create -n shiplorahub python=3.12 -y
conda activate shiplorahub

# Install PyTorch (adjust CUDA version to match your system)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install core dependencies
pip install diffusers transformers peft safetensors cma nevergrad numpy Pillow PyYAML tqdm
```

---

## Data & Model Preparation

1. **Download Base SDXL Model:** Download `stabilityai/stable-diffusion-xl-base-1.0` in Diffusers format.
2. **Download LoRA Expert Bank:** Download all 20 `.safetensors` expert checkpoints and `manifest.json` from [Hugging Face Models](https://huggingface.co/Awsteam7052/ShipLoraHub_Gradient-Free_Dynamic_LoRA_Composition_for_Few-Shot_Vessel_Generation).
3. **Download FG-MV20 Dataset:** Download the dataset from [Hugging Face Datasets](https://huggingface.co/datasets/Awsteam7052/FG-MV20) and organize each vessel class under your data root:

```text
Data/
└── <ClassName>/
    ├── few_shot_support/       # 5 support image-text pairs (support_1.png/.txt ... support_5.png/.txt)
    ├── Prompts/                # 50 independent test prompt .txt files
    └── ground_truth_images/    # 50+ high-resolution ground-truth images for FID / CLIP-I / DINOv2
```

Helper scripts in `Tools/` (`01-copy_image_text_pairs.py` through `06-batch_rename_fewshot.py`) are provided to assist with constructing orthogonal support/prompt splits and formatting prompt text files.

4. **Update Config Paths:** Before running any experiment, update the `paths:` section in the corresponding `config.yaml` files (`B4/src/Phase-1/config.yaml`, `B5/src/Phase-1/config.yaml`, `B6/src/Phase-1/config.yaml`, `B6/src/Phase-2/config.yaml`) to point to your local `base_model_dir`, `lora_dir`, `data_root`, and `output_root`.

---

## Usage

### Running ShipLoraHub (B6 — Ours)

#### Phase 1: Retrieve Top-$M$ Experts & Optimize Weights via CMA-ES

Phase 1 operates strictly on the 5-shot support set, the 19-expert held-out bank, and the base SDXL model (without accessing test prompts or ground-truth images), outputting `weights.json` per fold.

```bash
cd B6

# 1. Verify data integrity and LoRA mappings without loading SDXL
python src/Phase-1/run_phase1.py --dry-run

# 2. (Optional) Run 3-fold pilot validation (PassengerFerry, RescueVessels, Dredgers)
python src/Phase-1/run_phase1.py --pilot3 --yes

# 3. Run specific folds
python src/Phase-1/run_phase1.py --folds PassengerFerry,RescueVessels --yes

# 4. Run full 20-fold LOOCV
python src/Phase-1/run_phase1.py --yes
```

#### Phase 2: Generate Test Images with Composed LoRAs

Phase 2 loads `weights.json` produced in Phase 1, dynamically mounts the selected Top-$M$ LoRA adapters with their optimized weights $\mathbf{w}^*$, and runs SDXL inference (`Euler + simple/trailing`, 25 steps, CFG `5.5`, `1024×1024`, FP16 UNet + FP32 VAE).

```bash
cd B6

# Verify prompt file and weights.json mapping
python src/Phase-2/run_phase2.py --dry-run

# Run batch image generation
python src/Phase-2/run_phase2.py --yes
```

---

### Running Baselines (B1 – B5)

| Baseline | Method | Command |
| :--- | :--- | :--- |
| **B1** | Base SDXL (Zero-Shot) | `cd B1 && python src/b1_sdxl_zeroshot_promptfile_inference.py --run-all` |
| **B2** | Target LoRA (Upper Bound) | `cd B2 && python src/b2_sdxl_lora_expert_inference.py --prompt-file <prompts.txt> --lora-weight 0.65` |
| **B3** | Uniform Merge (19 Experts) | `cd B3 && python src/sdxl_kfold_lora_inference.py --prompt-file <prompts.txt>` |
| **B4** | Top-1 LoRA Retrieval | `cd B4 && python src/Phase-1/run_phase1.py` followed by `python src/Phase-2/run_phase2.py` |
| **B5** | 5-Shot Gradient Fine-Tuning | `cd B5 && python src/Phase-1/run_phase1.py --yes` followed by `python src/Phase-2/run_phase2.py` |

To reproduce the **2D Hyperparameter Sensitivity Grid Search** ($N_t \times \gamma$) on the support set:

```bash
cd B4
python src/Phase-1/run_phase1.py --sensitivity --timestep-counts 10,12,14,16 --lora-scales 0.1,0.2,0.4,0.6,0.8,1.0
```

---

## Experimental Results

### 1. 20-Fold LOOCV Quantitative Comparison

All metrics below are computed across all 20 LOOCV folds (`1,000` generated images per method, 50 prompts/class at `1024×1024`), reported as **Mean ± Std** (see `B6/tableA1_per_fold_full.csv` for complete per-fold results):

| Method | Gradient-Free | CLIP-I ↑ | DINOv2 ↑ | Clean-FID ↓ | CLIP-T ↑ | Cls-Acc (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1: Base SDXL (Zero-Shot)** | Yes | 0.7797 ± 0.0480 | 0.5777 ± 0.1592 | 71.82 ± 16.64 | 0.2199 ± 0.0127 | 55.80 ± 35.18 |
| **B3: Uniform Merge (19 LoRAs)** | Yes | 0.7908 ± 0.0449 | 0.6167 ± 0.1633 | 68.82 ± 15.54 | 0.2254 ± 0.0094 | 52.30 ± 39.98 |
| **B4: Top-1 LoRA Retrieval** | Yes | 0.7912 ± 0.0467 | 0.6083 ± 0.1616 | 66.15 ± 15.38 | 0.2259 ± 0.0097 | 52.80 ± 36.46 |
| **B5: 5-Shot Gradient FT (150 steps)** | No | 0.7993 ± 0.0502 | 0.6335 ± 0.1635 | 65.56 ± 17.72 | 0.2283 ± 0.0097 | 75.50 ± 24.78 |
| **B6: ShipLoraHub (Ours, Top-3 + CMA-ES)** | **Yes** | **0.7934 ± 0.0462** | **0.6140 ± 0.1575** | **65.20 ± 14.64** | **0.2265 ± 0.0100** | **55.70 ± 38.34** |
| *B2: Target LoRA (Reference)* | *N/A* | *0.7801 ± 0.0447* | *0.5772 ± 0.1583* | *70.96 ± 17.61* | *0.2266 ± 0.0082* | *54.20 ± 36.12* |

**Key Observations:**
- **Best Distribution Fidelity (Clean-FID):** ShipLoraHub (B6) achieves the lowest overall Clean-FID (**65.20**) among all evaluated methods, outperforming both gradient-free baselines (B1, B3, B4) and 5-shot gradient fine-tuning (B5, 65.56).
- **Consistent Gain over Single-Expert Retrieval:** Compared to Top-1 Retrieval (B4), ShipLoraHub improves across all five visual quality and semantic alignment metrics (CLIP-I, DINOv2, Clean-FID, CLIP-T, and Cls-Acc), with 18/20 folds passing the CMA-ES adaptation gate (`adapt_complete`) and 2 folds (`RescueVessels`, `FishingVessels`) safely falling back.

### 2. Retrieval Hyperparameter Calibration ($N_t \times \gamma$ Grid Search)

20-class mean ± std support-set denoising proxy MSE (↓) across 24 $(N_t, \gamma)$ configurations (calibrated strictly on the support set with zero test-set leakage):

| Timesteps ($N_t$) | $\gamma = 0.1$ | $\gamma = 0.2$ | $\gamma = 0.4$ | $\gamma = 0.6$ | $\gamma = 0.8$ | $\gamma = 1.0$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 10 | 0.13638 ± 0.01242 | 0.13629 ± 0.01242 | 0.13643 ± 0.01242 | 0.13693 ± 0.01246 | 0.13785 ± 0.01249 | 0.13925 ± 0.01267 |
| 12 | 0.13574 ± 0.01254 | 0.13566 ± 0.01253 | 0.13580 ± 0.01253 | 0.13630 ± 0.01254 | 0.13721 ± 0.01257 | 0.13862 ± 0.01274 |
| 14 | 0.13536 ± 0.01257 | 0.13526 ± 0.01257 | 0.13539 ± 0.01258 | 0.13585 ± 0.01261 | 0.13678 ± 0.01265 | 0.13817 ± 0.01281 |
| **16 (Selected)** | 0.13486 ± 0.01251 | **0.13477 ± 0.01250** | 0.13492 ± 0.01251 | 0.13543 ± 0.01254 | 0.13634 ± 0.01256 | 0.13774 ± 0.01273 |

$(N_t = 16, \gamma = 0.2)$ consistently achieves the lowest proxy MSE across **19 out of 20** vessel classes and is frozen as the global default for retrieval.

---

## License

This project, including the source code and associated model configurations, is released under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.

See the [CC BY-NC 4.0 Legal Code](https://creativecommons.org/licenses/by-nc/4.0/) for full details.
