# Reproducibility Guide

**Team:** `keithtyser`, `russcore`, `dzjiann`, `mitubant`, `ngyzly` (`Jensen's mole(cule)s`)  
**License:** MIT License for team-authored code and adapters ([LICENSE](LICENSE)); upstream libraries and open databases keep their original licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

This guide runs on any Linux workstation with CUDA GPUs. Set `CASMI_DATA_DIR` and `CASMI_REPO_DIR` before running data preparation, training, or packaging commands.

---

## 1. Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export CASMI_REPO_DIR="$PWD"
export CASMI_DATA_DIR="/path/to/casmi_data"
export PYTHON_BIN="$PWD/.venv/bin/python"
export PYTHONPATH="$PWD/src/train:$PWD/src/serve:$PWD/src/build:$PWD/src/vendor:$PWD/src/vendor/casmi_v2"
```

Exact chemistry version: `rdkit==2026.03.3` matches the official competition metric wheel.

---

## 2. Data Acquisition and Provenance

Place the following open and competition datasets under `$CASMI_DATA_DIR`:

1. **Competition data:** Download `train.parquet` and `test.parquet` from [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
2. **Open structure databases:**
   - [PubChem](https://pubchem.ncbi.nlm.nih.gov/) neutral-mass metadata (`CC0`): [Kaggle package](https://www.kaggle.com/datasets/russcore/casmi-clean-pubchem-meta-v1)
   - [LOTUS](https://zenodo.org/search?q=LOTUS%20natural%20products) (`CC BY 4.0`) and [COCONUT 2.0](https://zenodo.org/search?q=COCONUT%20natural%20products) (`CC0`, with commercial AnalytiCon/MEGx rows excluded): [Kaggle package](https://www.kaggle.com/datasets/russcore/casmi-npdb-bank-20261203)
   - Additional open structure sources used during Stage 1 preparation: [LIPID MAPS LMSD](https://lipidmaps.org/databases/lmsd) (`CC BY 4.0`), [EBI ChEBI](https://www.ebi.ac.uk/chebi/downloads) (`CC BY 4.0`), [PubChemLite](https://zenodo.org/search?q=PubChemLite) (`CC BY 4.0`), and [NPAtlas](https://www.npatlas.org/static/downloads/NPAtlas_download.tsv) (`CC BY-NC 4.0`, permitted under the [host clarification](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330)).
3. **Open reference spectral libraries:** [MSnLib v8](https://zenodo.org/records/21105617), [MassBank 2026.03](https://github.com/MassBank/MassBank-data/releases/tag/2026.03), [GNPS legacy](https://external.gnps2.org/gnpslibrary), [GNPS2 additions](https://library.gnps2.org/libraries), and [MoNA](https://mona.fiehnlab.ucdavis.edu/downloads). We exclude NIST20/23, METLIN, commercial AnalytiCon/MEGx subsets, BMDMS-NP (`AGPL`), and historical CASMI test benchmarks.
4. **Pretrained Stage 1 checkpoints and base Transformers:** Download the Kaggle datasets listed in [README.md](README.md) into `$CASMI_DATA_DIR/data/`, or train Stage 1 from scratch using Section 3.

Expected base Transformer paths under `$CASMI_DATA_DIR/data/`:
- `r316_weights/ckpt.pt` (316M multi-scan backbone)
- `r316_weights/teacher.pt` (5th distillation-teacher backbone for conservative blend)
- `s12_pm9/long11.pt` and `s12_pm9/vocabulary.json`
- `v10_assets/v10_scheme1_weights/long10_3296k_fp32.pt`
- `v10_assets/v10_scheme1_weights/npspec_2600k_fp32.pt`

---

## 3. Stage 1 Preparation and Training

All Stage 1 builders, neural trainers, GBDT ranker trainers, and runtime scripts live under `src/train/`, `src/serve/`, `src/build/`, and `src/vendor/`.

### Step 3A: Deterministic 5-Fold Split and Open Index Builders
Reconstruct the 277,566-structure identity-disjoint 5-fold split directly from `train.parquet` (verifies SHA-256 `54a1ea3cf4b7a4995138ee7481c7595fed32e050dee3e17d233487daa5cc1c5e`):

```bash
python src/train/rebuild_identity_folds.py \
  --train-parquet "$CASMI_DATA_DIR/raw/train.parquet" \
  --out-dir "$CASMI_REPO_DIR/var/rebuilt_identity_folds_v1"

# Build training packs, open reference spectral library (ExtLib v4), PubChem metadata, and natural-product tier
python src/train/build_clean_pack_v4.py
python src/train/build_clean_pack_v4_ce_sidecar.py
python src/train/build_raw_adduct_sidecar.py
python src/train/build_pack_morgan4096.py
python src/train/build_extlib_v4_clean.py
python src/train/build_tier1_clean_cc0.py
python src/train/build_clean_d9_pubchem_fallback.py
python src/train/build_mist_timstof_pack.py

# Rebuild exact LOTUS 260413 + COCONUT 2026-10 TSV bank (476,092 rows, SHA-256 verified)
# Inputs: 260413_frozen_metadata.csv.gz (https://zenodo.org/records/19360665)
#         coconut_csv-10-2026.zip (https://coconut.s3.uni-jena.de/prod/downloads/2026-10/coconut_csv-10-2026.zip)
python src/train/rebuild_bank.py \
  --lotus-gz "$CASMI_DATA_DIR/raw/260413_frozen_metadata.csv.gz" \
  --coconut-zip "$CASMI_DATA_DIR/raw/coconut_csv-10-2026.zip" \
  --workers 8 \
  --out "$CASMI_DATA_DIR/clean/npdb-bank-lotus260413-coconut202610.tsv"
```

### Step 3B: Stage 1 Scoring Families, Auxiliary Models, and `FIORA-v2`
Train the Stage 1 neural families across the 5 identity-disjoint folds:

```bash
# All 7 Stage 1 scoring families (5-fold each) + auxiliary prior
python src/train/train_formula_cf.py
python src/train/colab_mist_timstof.py
python src/train/train_frnet_clean.py
python src/train/train_fragsubstruct_crossenc_411k.py
python src/train/train_specpred_hr_411k.py
python src/train/train_specpred_gine_411k_ddp.py
python src/train/train_specgpt_storyteller_411k.py
python src/train/train_aprior_v2.py

# Auxiliary retrieval, isomer-ranking, and FIORA-v2 bond-cleavage families
# Deployed FIORA-v2 weights used --steps 20000 --k-hard 3 (bfloat16, not the 24,000 default)
# and retained the best checkpoint per fold (steps: 20000, 18000, 18000, 18000, 16000 for folds 0,1,3,4,2).
python src/train/train_fiora_v2_bondcleave.py --folds 0 --steps 20000 --k-hard 3
python src/train/train_fiora_v2_bondcleave.py --folds 1,3,4,2 --steps 20000 --k-hard 3
python src/train/train_clean_dreams_v1.py
python src/train/train_dreams_isorank_v2.py
python src/train/train_fm_isorank_s2p.py
python src/train/train_clean_fp4096.py
python src/train/train_clean_peakfp_v1_gpu.py
python src/train/train_clean_fpnet_pb_v2.py
python src/train/train_clean_peakfp_pb_v1.py
python src/train/train_mist2026_v2_multispec_gine.py
```

### Step 3C: Base Bidirectional Transformers and De Novo Decoders
Pretrain the autoregressive peak-and-SMILES bidirectional Transformers (`r316`, `long11`, `long10`, `npspec`, and `t7`) and optional NP de novo LoRA. Note the verified parent lineage: `long11` (`3,300k`) branched from `long10` at step `3,250,000`, while `npspec` (`2,600k`) branched from `long10` at step `2,200,000` (not from the final exported `long10_3296k`).

```bash
python src/train/train_spectrum_likelihood.py --help
python src/train/train_scheme1_np_denovo_v1.py --help
```

### Step 3D: Stage 1 Rankers, Gated Two-Head Meta-Rankers, and Parity Check
Run out-of-fold scoring, fit the monotone first-stage ranker (`36` LightGBM + `12` XGBoost + `4` ListNet weight vectors), train the gated two-head LightGBM rankers, and package Stage 1 inference assets:

```bash
python src/train/run_clean7_oof_fold.py
python src/train/train_clean7_ranker.py
python src/train/train_v8d_symm16fam_deploy_cpu.py
python src/train/train_v10_export_and_parity.py
python src/train/build_v11_assets.py
python src/train/export_v11b_reth3_cpu.py

# Stage Kaggle bundles and verify Stage 1 serving parity
python src/build/build_clean7_kaggle_bundle.py
python src/build/stage_v11_kaggle_pack.py
python src/build/stage_v11e2_kaggle_pack.py
python src/build/test_v11_parity_cpu.py
```

---

## 4. Stage 2 Training (Bidirectional Reranker Adapters)

All Stage 2 scripts default `--base` to `$CASMI_DATA_DIR` (or `./data` if unset) and verify zero overlap against the 755 canonical tautomer holdout keys before step zero.

### Step 4A: Real-Only Hard-Isomer Adapter (Long Scans, Measured Only)
```bash
python src/train/train_v15_scheme1_hardiso_lora.py \
  --base "$CASMI_DATA_DIR" \
  --arch long10 --r 64 --alpha 128 --folds 0,1,2,3,4
```

### Step 4B: Synthetic `FIORA-v2` Corpus and Mixed + Isomer Rounds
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

### Step 4C: Final Round (Sparse Peaks, Instrument Dropout, 24-Candidate Slates)
```bash
# Preview commands and verify zero holdout overlap before training
bash src/train/train_reranker.sh plan
bash src/train/train_reranker.sh audit

# Train all 4 x 5 folds on measured spectra only (synth_frac=0, inst_drop_prob=0.50, sparse_peak_prob=0.50)
bash src/train/train_reranker.sh train
```

To train the conservative 5-Transformer adapters (`0.476` Private LB blend), run `src/train/train_v21_fm_instdrop.py --base "$CASMI_DATA_DIR"`.

### Step 4D: INT8 Quantization and Packaging
```bash
# Package selected 4-Transformer reranker bundle (verifies per-factor INT8 cosine > 0.99995)
python src/build/package_reranker_weights.py --base "$CASMI_DATA_DIR" --selection-json configs/selected.json

# Optional: package conservative 5-Transformer + MIST + IsoCross bundle
python src/build/package_conservative_weights.py --base "$CASMI_DATA_DIR"
```

### Step 4E: 635-Molecule Stage 1 Replay Evaluation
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
