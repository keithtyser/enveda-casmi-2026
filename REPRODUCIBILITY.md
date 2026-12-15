# Reproducibility Guide

**Team:** `keithtyser`, `russcore`, `dzjiann`, `mitubant`, `ngyzly` (`Jensen's mole(cule)s`)  
**License:** MIT License (code and adapters; external open databases keep their upstream licenses)

This guide runs on any Linux workstation with CUDA GPUs. Set `CASMI_DATA_DIR` to your local data directory before running training or packaging commands.

---

## 1. Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export CASMI_DATA_DIR="/path/to/casmi_data"
export PYTHON_BIN="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD/src/train:$PWD/src/serve:$PWD/src/build:$PWD/src/vendor"
```

Exact chemistry version: `rdkit==2026.03.3` matches the official competition metric wheel.

---

## 2. Data Acquisition and Provenance

Place the following open and competition datasets under `$CASMI_DATA_DIR`:

1. **Competition data:** Download `train.parquet` and `test.parquet` from [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
2. **Open structure databases:**
   - [PubChem](https://pubchem.ncbi.nlm.nih.gov/) neutral-mass metadata (`CC0`): [Kaggle package](https://www.kaggle.com/datasets/russcore/casmi-clean-pubchem-meta-v1)
   - [LOTUS](https://zenodo.org/search?q=LOTUS%20natural%20products) (`CC BY 4.0`) and [COCONUT 2.0](https://zenodo.org/search?q=COCONUT%20natural%20products) (`CC0`, with commercial AnalytiCon/MEGx rows removed): [Kaggle package](https://www.kaggle.com/datasets/russcore/casmi-npdb-bank-20261203)
   - Additional open structure sources used during Stage 1 preparation: [LIPID MAPS LMSD](https://lipidmaps.org/databases/lmsd) (`CC BY 4.0`), [EBI ChEBI](https://www.ebi.ac.uk/chebi/downloads) (`CC BY 4.0`), [PubChemLite](https://zenodo.org/search?q=PubChemLite) (`CC BY 4.0`), and [NPAtlas](https://www.npatlas.org/static/downloads/NPAtlas_download.tsv) (`CC BY-NC 4.0`, permitted under the [host clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330)).
3. **Open reference spectral libraries:** [MSnLib v8](https://zenodo.org/records/21105617), [MassBank 2026.03](https://github.com/MassBank/MassBank-data/releases/tag/2026.03), [GNPS legacy](https://external.gnps2.org/gnpslibrary), [GNPS2 additions](https://library.gnps2.org/libraries), and [MoNA](https://mona.fiehnlab.ucdavis.edu/downloads). We exclude NIST20/23, METLIN, commercial AnalytiCon/MEGx subsets, BMDMS-NP (`AGPL`), and historical CASMI test benchmarks.
4. **Stage 1 checkpoints and base Transformers:** Download the Kaggle datasets listed in [README.md](README.md) into `$CASMI_DATA_DIR/data/` (or train them from scratch using the Stage 1 training scripts in `src/train/` once merged).

Expected base Transformer paths under `$CASMI_DATA_DIR/data/`:
- `r316_weights/ckpt.pt` (316M multi-scan backbone)
- `r316_weights/teacher.pt` (5th distillation-teacher backbone for conservative blend)
- `s12_pm9/long11.pt` and `s12_pm9/vocabulary.json`
- `v10_assets/v10_scheme1_weights/long10_3296k_fp32.pt`
- `v10_assets/v10_scheme1_weights/npspec_2600k_fp32.pt`

---

## 3. Stage 1 Training (Seven Scoring Families, Base Transformers, Gated Rankers)

Stage 1 training scripts belong directly under `src/train/` alongside the Stage 2 trainers and cover four components (pending merge from `russcore`):

1. **Database and reference spectral index builders:** PubChem neutral-mass lookup (`CC0`), LOTUS and COCONUT natural-product bank (AnalytiCon/MEGx excluded), and open reference spectral indices (MSnLib, MassBank, GNPS, MoNA).
2. **Seven 5-fold Stage 1 scoring families:** `FormulaCF`, `MIST`, `FRNet`, fragment cross-encoder, high-resolution forward spectrum predictor, `GINE` spectrum predictor, and `SpecGPT`, plus auxiliary retrieval fingerprint models and the 5-fold `FIORA-v2` training entry point.
3. **Stage 1 rankers:** First ranker (40 LightGBM + 12 XGBoost over 106 features with monotonicity constraints) and the three gated two-head LightGBM rankers.
4. **Base bidirectional Transformers:** Pretraining for the four 5-fold backbones (`r316`, `npspec`, `long11`, `long10`) and the fifth teacher backbone (`t7`).

All pretrained Stage 1 weights and inference assets are linked in [README.md](README.md).

---

## 4. Stage 2 Training (Bidirectional Reranker Adapters)

All scripts default `--base` to `$CASMI_DATA_DIR` (or `./data` if unset) and verify zero overlap against the 755 canonical tautomer holdout keys before step zero.

### Step A: Real-Only Hard-Isomer Adapter (Long Scans, Measured Only)
```bash
python src/train/train_v15_scheme1_hardiso_lora.py   --base "$CASMI_DATA_DIR"   --arch long10 --r 64 --alpha 128 --folds 0,1,2,3,4
```

### Step B: Synthetic FIORA-v2 Corpus and Mixed + Isomer Rounds
Generate 1.5 million synthetic spectra (250,000 structures across `[M+H]+` and `[M-H]-` at 10, 20, and 40 eV) using our 5-fold `FIORA-v2` simulator (`src/train/clean_fiora_v2_model.py`):

```bash
python src/train/build_clean_synth_corpus.py --base "$CASMI_DATA_DIR" --prepare-only
CUDA_VISIBLE_DEVICES=0 python src/train/build_clean_synth_corpus.py --base "$CASMI_DATA_DIR" --num-shards 2 --shard-id 0 &
CUDA_VISIBLE_DEVICES=1 python src/train/build_clean_synth_corpus.py --base "$CASMI_DATA_DIR" --num-shards 2 --shard-id 1 &
wait

python src/train/train_v18_synth_selfdistill_v2.py --base "$CASMI_DATA_DIR" --arch r316   --folds 0,1,2,3,4
python src/train/train_v18_synth_selfdistill_v2.py --base "$CASMI_DATA_DIR" --arch npspec --folds 0,1,2,3,4
python src/train/train_v18_synth_selfdistill_v2.py --base "$CASMI_DATA_DIR" --arch long11 --folds 0,1,2,3,4
```

### Step C: Final Round (Sparse Peaks, Instrument Dropout, 24-Candidate Slates)
```bash
# Preview commands and verify zero holdout overlap before training
bash src/train/train_reranker.sh plan
bash src/train/train_reranker.sh audit

# Train all 4 x 5 folds on measured spectra only (synth_frac=0, inst_drop_prob=0.50, sparse_peak_prob=0.50)
bash src/train/train_reranker.sh train
```

To train the conservative 5-Transformer adapters (`0.476` Private LB blend), run `src/train/train_v21_fm_instdrop.py --base "$CASMI_DATA_DIR"`.

### Step D: INT8 Quantization and Packaging
```bash
# Package selected 4-Transformer reranker bundle (verifies per-factor INT8 cosine > 0.99995)
python src/build/package_reranker_weights.py --base "$CASMI_DATA_DIR" --selection-json configs/selected.json

# Optional: package conservative 5-Transformer + MIST + IsoCross bundle
python src/build/package_conservative_weights.py --base "$CASMI_DATA_DIR"
```

### Step E: 635-Molecule Stage 1 Replay Evaluation
```bash
python src/train/score_v215_635.py --base "$CASMI_DATA_DIR" --device cuda:0
python src/train/score_v215_635.py --base "$CASMI_DATA_DIR" --eval-only --truth-csv "$CASMI_DATA_DIR/data/clean_holdout_v2/truth_all.csv"
```

---

## 5. Offline Kaggle Inference

1. Regenerate the inference notebook from config (or open `notebooks/casmi26-v22-0-m6-p2-t4x2.ipynb` directly):
   ```bash
   python src/build/build_inference_notebook.py --config configs/selected.json --out-dir notebooks/
   ```
2. Attach the competition data, `keithtyser/casmi26-v18-assets-v1`, and the 10 datasets listed in [README.md](README.md) with Internet disabled.
3. Run `Save & Run All` on Kaggle `GPU T4 x2` and validate smoke outputs:
   ```bash
   python src/build/validate_smoke_output.py <smoke_out_dir>
   ```
4. To reproduce the `0.476` Private LB conservative blend, run `notebooks/casmi26-v21-1-clean-varpres-t4x2.ipynb` with `configs/conservative.json` against variation `5` of `keithtyser/casmi26-v18-assets-v1`.
