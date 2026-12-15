# Entry Points

This file lists the commands for data preparation, training, and prediction. All paths default to `SETTINGS.json` and the `CASMI_DATA_DIR` / `CASMI_REPO_DIR` environment variables. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full options and data provenance.

```bash
export CASMI_REPO_DIR="$PWD"
export CASMI_DATA_DIR="./data"
export PYTHONPATH="$PWD/src/train:$PWD/src/serve:$PWD/src/build:$PWD/src/vendor:$PWD/src/vendor/casmi_v2"
```

## 1. Data Preparation (`prepare_data`)

Reads raw competition `train.parquet` from `RAW_DATA_DIR` and open databases under `CASMI_DATA_DIR`, then writes clean splits, spectral indices, and synthetic spectra to `CLEAN_DATA_DIR` without modifying raw inputs.

```bash
# Deterministic 5-fold identity-disjoint split (277,566 structures)
python src/train/rebuild_identity_folds.py \
  --train-parquet "$CASMI_DATA_DIR/raw/train.parquet" \
  --out-dir "$CASMI_REPO_DIR/var/rebuilt_identity_folds_v1"

# Build Stage 1 training packs, open reference spectral library, PubChem metadata, and natural-product tier
python src/train/build_clean_pack_v4.py
python src/train/build_clean_pack_v4_ce_sidecar.py
python src/train/build_raw_adduct_sidecar.py
python src/train/build_pack_morgan4096.py
python src/train/build_extlib_v4_clean.py
python src/train/build_tier1_clean_cc0.py
python src/train/build_clean_d9_pubchem_fallback.py
python src/train/build_mist_timstof_pack.py

# Build Stage 2 FIORA-v2 synthetic spectrum corpus (1.5M spectra across 250k structures)
python src/train/build_clean_synth_corpus.py --base "$CASMI_DATA_DIR" --prepare-only
CUDA_VISIBLE_DEVICES=0 python src/train/build_clean_synth_corpus.py --base "$CASMI_DATA_DIR" --num-shards 2 --shard-id 0 &
CUDA_VISIBLE_DEVICES=1 python src/train/build_clean_synth_corpus.py --base "$CASMI_DATA_DIR" --num-shards 2 --shard-id 1 &
wait
```

## 2. Training (`train`)

Reads processed packs from `CLEAN_DATA_DIR` and base checkpoints from `CHECKPOINT_DIR`, then writes trained 5-fold weights and INT8 bundles to `MODEL_DIR`.

```bash
# Stage 1: Seven 5-fold scoring families + auxiliary prior
python src/train/train_formula_cf.py
python src/train/colab_mist_timstof.py
python src/train/train_frnet_clean.py
python src/train/train_fragsubstruct_crossenc_411k.py
python src/train/train_specpred_hr_411k.py
python src/train/train_specpred_gine_411k_ddp.py
python src/train/train_specgpt_storyteller_411k.py
python src/train/train_aprior_v2.py

# Stage 1: Auxiliary retrieval, isomer-ranking, and FIORA-v2 models
python src/train/train_fiora_v2_bondcleave.py
python src/train/train_clean_dreams_v1.py
python src/train/train_dreams_isorank_v2.py
python src/train/train_fm_isorank_s2p.py
python src/train/train_clean_fp4096.py
python src/train/train_clean_peakfp_v1_gpu.py
python src/train/train_clean_fpnet_pb_v2.py
python src/train/train_clean_peakfp_pb_v1.py
python src/train/train_mist2026_v2_multispec_gine.py

# Stage 1: Base bidirectional Transformers (r316, long11, long10, npspec, t7)
python src/train/train_spectrum_likelihood.py --help
python src/train/train_scheme1_np_denovo_v1.py --help

# Stage 1: OOF scoring, monotone ranker (40 LGB + 12 XGB), and gated two-head LightGBM rankers
python src/train/run_clean7_oof_fold.py
python src/train/train_clean7_ranker.py
python src/train/train_v8d_symm16fam_deploy_cpu.py
python src/train/train_v10_export_and_parity.py
python src/train/build_v11_assets.py
python src/train/export_v11b_reth3_cpu.py

# Stage 2: Bidirectional Transformer LoRA rerankers (4 architectures x 5 folds)
python src/train/train_v15_scheme1_hardiso_lora.py --base "$CASMI_DATA_DIR" --arch long10 --r 64 --alpha 128 --folds 0,1,2,3,4
python src/train/train_v18_synth_selfdistill_v2.py --base "$CASMI_DATA_DIR" --arch r316   --folds 0,1,2,3,4
python src/train/train_v18_synth_selfdistill_v2.py --base "$CASMI_DATA_DIR" --arch npspec --folds 0,1,2,3,4
python src/train/train_v18_synth_selfdistill_v2.py --base "$CASMI_DATA_DIR" --arch long11 --folds 0,1,2,3,4
bash src/train/train_reranker.sh audit
bash src/train/train_reranker.sh train

# Quantize and package Stage 2 reranker bundle (selected blend)
python src/build/package_reranker_weights.py --base "$CASMI_DATA_DIR" --selection-json configs/selected.json
```

## 3. Prediction (`predict`)

Generates `submission.csv` (`molecule_id,smiles`, 1 to 25 semicolon-separated SMILES per molecule) offline on Kaggle `GPU T4 x2` with Internet disabled, reading test data from `KAGGLE_INPUT_DIR` and checkpoints from the attached Kaggle datasets and model.

```bash
# Regenerate the offline inference notebook from config (or run notebooks/casmi26-v22-0-m6-p2-t4x2.ipynb directly)
python src/build/build_inference_notebook.py --config configs/selected.json --out-dir notebooks/

# Validate generated submission.csv after notebook execution
python src/build/validate_smoke_output.py ./submissions

# Optional: run Stage 1 CPU serving parity suite and 635-molecule Stage 1 replay evaluation
python src/build/test_v11_parity_cpu.py
python src/train/score_v215_635.py --base "$CASMI_DATA_DIR" --device cuda:0
```
