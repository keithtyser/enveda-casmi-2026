# Enveda CASMI 2026 Solution (`Jensen's mole(cule)s`)

Code, configurations, figures, and reproduction instructions for our 4th-place solution (`0.465` Private LB, `0.526` Public LB) in [Enveda CASMI 2026 - Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).

- **Team:** `keithtyser`, `russcore`, `dzjiann`, `mitubant`, `ngyzly`
- **Selected blend:** `0.465` Private LB / `0.526` Public LB ([selected inference notebook](https://www.kaggle.com/code/keithtyser/casmi26-v22-0-m6-p2-t4x2))
- **Conservative blend:** `0.476` Private LB / `0.524` Public LB ([conservative inference notebook](https://www.kaggle.com/code/keithtyser/casmi26-v21-1-clean-varpres-t4x2))
- **License:** [MIT License](LICENSE) for our code and adapters; open external databases and third-party packages keep their original licenses.

## Repository Layout

```text
.
├── LICENSE                  # MIT License
├── README.md                # Overview and links
├── WRITEUP.md               # Full solution writeup with figures
├── REPRODUCIBILITY.md       # End-to-end data, training, packaging, and inference guide
├── requirements.txt         # Pinned dependencies (RDKit 2026.03.3)
├── configs/
│   ├── selected.json        # Selected 4-Transformer blend config (0.465 Private LB)
│   └── conservative.json    # Conservative 5-Transformer + MIST + IsoCross config (0.476 Private LB)
├── figures/                 # 300-DPI figures referenced in WRITEUP.md
├── notebooks/               # Offline Kaggle inference notebooks for both blends
└── src/
    ├── build/               # INT8 weight packagers, notebook builder, smoke validator
    ├── serve/               # Bidirectional reranker overlay and KV-cache scorer
    ├── train/               # Stage 1 & Stage 2 trainers, FIORA-v2 synthetic generator, 635-mol replay eval
    └── vendor/casmi/        # Minimal tokenization and spectrum-likelihood runtime
```

## Quick Start

1. Read [WRITEUP.md](WRITEUP.md) for the full method, local validation design, worked rescaling example, and leaderboard ablations.
2. Follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md) to prepare data, train the bidirectional reranker adapters on any Linux GPU machine, quantize weights to INT8, and reproduce offline Kaggle inference.

## Kaggle Assets

- **Notebooks:** [Selected blend](https://www.kaggle.com/code/keithtyser/casmi26-v22-0-m6-p2-t4x2) | [Conservative blend](https://www.kaggle.com/code/keithtyser/casmi26-v21-1-clean-varpres-t4x2)
- **Reranker model weights:** [Quantized bidirectional Transformer adapters](https://www.kaggle.com/models/keithtyser/casmi26-v18-assets-v1)
- **Stage 1 datasets and base weights:**
  - [Seven-family scoring weights and reference spectra](https://www.kaggle.com/datasets/russcore/casmi-clean-d9-7of11-assets-v1)
  - [Stage 1 scoring code](https://www.kaggle.com/datasets/russcore/casmi-clean-d9-7of11-code-v7)
  - [PubChem neutral-mass metadata](https://www.kaggle.com/datasets/russcore/casmi-clean-pubchem-meta-v1)
  - [LOTUS and COCONUT natural-product bank](https://www.kaggle.com/datasets/russcore/casmi-npdb-bank-20261203)
  - [Gated ranker weights and decoder assets](https://www.kaggle.com/datasets/russcore/casmi-clean-v11e2-fixed-v1)
  - [Stage 1 base Transformer weights](https://www.kaggle.com/datasets/russcore/casmi-clean-v11-assets-v1)
  - [Fusion code](https://www.kaggle.com/datasets/russcore/casmi-fusion-d9s3-v4)
  - [Multi-scan 316M base Transformer weights](https://www.kaggle.com/datasets/russcore/casmi-r316-weights)
  - [Long-scan base Transformer weights and tokenizer](https://www.kaggle.com/datasets/russcore/casmi-token-submission-s12-pm9)
  - [Official RDKit 2026.03.3 wheel](https://www.kaggle.com/datasets/metric/rdkit-2026-3-3-wheel)
