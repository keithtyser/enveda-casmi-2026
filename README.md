# Enveda CASMI 2026 Solution (`Jensen's mole(cule)s`)

Code, configurations, figures, and reproduction instructions for our 4th-place solution (`0.465` Private LB, `0.526` Public LB) in [Enveda CASMI 2026 - Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

- **Team:** `keithtyser`, `russcore`, `dzjiann`, `mitubant`, `ngyzly`
- **Selected blend:** `0.465` Private LB / `0.526` Public LB ([selected inference notebook](https://www.kaggle.com/code/keithtyser/casmi26-v22-0-m6-p2-t4x2))
- **Conservative blend:** `0.476` Private LB / `0.524` Public LB ([conservative inference notebook](https://www.kaggle.com/code/keithtyser/casmi26-v21-1-clean-varpres-t4x2))
- **License:** [MIT License](LICENSE) for team-authored code and adapters. Upstream libraries, pretrained checkpoints, and open external databases keep their original licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## Repository Layout

See [directory_structure.txt](directory_structure.txt) for the full folder tree.

```text
.
├── LICENSE                  # MIT License
├── THIRD_PARTY_NOTICES.md   # Upstream code, checkpoint, and open database notices
├── README.md                # Overview, environment specs, assumptions, and Kaggle links
├── WRITEUP.md               # Full solution writeup with 300-DPI figures
├── REPRODUCIBILITY.md       # End-to-end data, training, packaging, and inference guide
├── entry_points.md          # Data prep, training, and prediction command reference
├── SETTINGS.json            # Base directory path configuration
├── directory_structure.txt  # Directory tree snapshot
├── requirements.txt         # Exact pinned dependencies (RDKit 2026.3.3)
├── configs/
│   ├── selected.json        # Selected 4-Transformer blend config (0.465 Private LB)
│   └── conservative.json    # Conservative 5-Transformer + MIST + IsoCross config (0.476 Private LB)
├── figures/                 # 300-DPI figures referenced in WRITEUP.md
├── notebooks/               # Offline Kaggle inference notebooks for both blends
└── src/
    ├── build/               # Stage 1/2 Kaggle packagers, INT8 quantizers, parity tests, notebook builder
    ├── serve/               # Stage 1 retrieval/fusion/gated-ranker runtime and Stage 2 bidirectional reranker
    ├── train/               # Split/index builders, Stage 1 & Stage 2 trainers, FIORA-v2 simulator, replay eval
    └── vendor/              # Shared modules: casmi, casmi_v2, dz_code (DreaMS), mist (MIST)
```

## Hardware, OS, and Software Environment

- **Training hardware:** Linux CUDA workstations (8 to 96 CPU cores, 24 to 512 GB system RAM, NVIDIA RTX 3090 24 GB / RTX 4090 24 GB / RTX 5090 32 GB / A100 80 GB / H100 80 GB / GB10 128 GB GPUs depending on model family). Stage 2 LoRA reranker fine-tuning runs on 1 to 2 CUDA GPUs with 24+ GB VRAM.
- **Inference hardware (Kaggle):** Offline Kaggle `GPU T4 x2` (`2x NVIDIA Tesla T4 16 GB`, 4 vCPUs, ~31 GB RAM, Internet disabled, completes within the 9-hour runtime limit; notebook metadata records Python `3.13.16`).
- **OS and platform:** Ubuntu 22.04 / 24.04 LTS (x86_64), Python 3.12 / 3.13, CUDA 12.x.
- **Dependencies:** Install exact pinned versions via `pip install -r requirements.txt` (requires `rdkit==2026.3.3`, matching Kaggle's official `metric/rdkit-2026-3-3-wheel`).

## Configuration Files

- **`SETTINGS.json`:** Top-level path configuration defining `RAW_DATA_DIR`, `CLEAN_DATA_DIR`, `MODEL_DIR`, `CHECKPOINT_DIR`, `CONFIG_DIR`, `NOTEBOOK_DIR`, and `SUBMISSION_DIR`. Set `CASMI_DATA_DIR` and `CASMI_REPO_DIR` to override defaults on any machine.
- **`configs/selected.json`:** Exact inference parameters, adapter selection, and blend weights for the selected `0.465` Private LB submission.
- **`configs/conservative.json`:** Exact inference parameters for the `0.476` Private LB conservative blend.
- **`notebooks/kernel-metadata.json`:** Kaggle kernel configuration specifying attached datasets, model variation, `enable_gpu: true`, and `enable_internet: false`.

## Important Side Effects and Key Assumptions

- **No in-place mutation of raw data:** All preprocessing and training scripts read `train.parquet` and open databases as read-only inputs and write derived artifacts into separate output directories (`$CASMI_DATA_DIR` / `var/`).
- **Zero holdout overlap check:** Stage 2 trainers assert zero overlap against the 755-molecule holdout tautomer keys before step zero and abort if any overlap is detected.
- **Exact RDKit canonicalization:** Metric-key equivalence requires `rdkit==2026.3.3` with stereochemistry stripped before tautomer canonicalization. Using a different RDKit release can change canonical tautomer keys.
- **Offline inference assumption:** The Kaggle notebooks assume all 10 attached datasets and `keithtyser/casmi26-v18-assets-v1` are mounted under `/kaggle/input` with Internet disabled, and enforce internal wall-clock deadlines so a valid `submission.csv` is always written.

## Quick Start

1. Read [WRITEUP.md](WRITEUP.md) for the full method, local validation design, worked rescaling example, and leaderboard ablations.
2. See [entry_points.md](entry_points.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for data preparation, training, quantization, and offline Kaggle prediction commands.

## Kaggle Assets

- **Notebooks:** [Selected blend](https://www.kaggle.com/code/keithtyser/casmi26-v22-0-m6-p2-t4x2) | [Conservative blend](https://www.kaggle.com/code/keithtyser/casmi26-v21-1-clean-varpres-t4x2)
- **Reranker model weights:** [Quantized bidirectional Transformer adapters](https://www.kaggle.com/models/keithtyser/casmi26-v18-assets-v1)
- **Stage 1 datasets and base weights:**
  - [Seven-family scoring weights and reference spectra](https://www.kaggle.com/datasets/russcore/casmi-clean-d9-7of11-assets-v1)
  - [Stage 1 scoring code and auxiliary weights](https://www.kaggle.com/datasets/russcore/casmi-clean-d9-7of11-code-v7)
  - [PubChem neutral-mass metadata](https://www.kaggle.com/datasets/russcore/casmi-clean-pubchem-meta-v1)
  - [LOTUS and COCONUT natural-product bank](https://www.kaggle.com/datasets/russcore/casmi-npdb-bank-20261203)
  - [Gated ranker weights and decoder assets](https://www.kaggle.com/datasets/russcore/casmi-clean-v11e2-fixed-v1)
  - [Stage 1 base Transformer weights](https://www.kaggle.com/datasets/russcore/casmi-clean-v11-assets-v1)
  - [Fusion code](https://www.kaggle.com/datasets/russcore/casmi-fusion-d9s3-v4)
  - [Multi-scan 316M base Transformer weights](https://www.kaggle.com/datasets/russcore/casmi-r316-weights)
  - [Long-scan base Transformer weights and tokenizer](https://www.kaggle.com/datasets/russcore/casmi-token-submission-s12-pm9)
  - [Official RDKit 2026.03.3 wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel)
