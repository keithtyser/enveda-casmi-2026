#!/usr/bin/env bash
# Each GPU runs one queue. Each trainer owns all five folds and both exports.
set -euo pipefail
cd "$(dirname "$0")"
BASE="${CASMI_DATA_DIR:-./data}"
PY="${PYTHON_BIN:-python3}"
OUT="$BASE/runs/ws64_v215_sparse_deep"
IOUT="$BASE/runs/ws64_v215_isocross_sparse"
TRUTH="$BASE/data/clean_holdout_v2/truth_all.csv"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mode=${1:-}
shared=(--base "$BASE" --folds 0,1,2,3,4 --workers 12 --synth-frac 0
        --inst-drop-prob 0.50 --sparse-peak-prob 0.50 --sparse-k-min 10 --sparse-k-max 55
        --int-jitter 0.15 --soup-alpha 0.5 --save-if-no-improve)

run_trainer() {
    local gpu=$1
    shift
    local cmd=("$PY" -B -u "$@" "${shared[@]}")
    case "$mode" in
        plan)  printf 'CUDA_VISIBLE_DEVICES=%s' "$gpu"
               printf ' %q' "${cmd[@]}" --device cuda:0
               printf '\n' ;;
        audit) CUDA_VISIBLE_DEVICES="" "${cmd[@]}" --audit-only --device cpu ;;
        train) CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" --device cuda:0 ;;
    esac
}

run_fm() {
    local gpu=$1 arch=$2 stage=$3 steps=$4
    local init="$BASE/runs/v18_synth_${arch}_${stage}"
    local adapter=(--r 128 --alpha 256)
    if [[ $stage == v15 ]]; then
        init="$BASE/runs/v15_scheme1_hardiso_lora/$arch"
        adapter=(--r 64 --alpha 128 --allow-v15-parent)
    fi
    run_trainer "$gpu" train_v215_fm_sparse_deep.py \
        --arch "$arch" --init-dir "$init" --init-stage "$stage" "${adapter[@]}" \
        --out-dir "$OUT/$arch" --audit-dir "$BASE/data/v18_synth_corpus/audit" \
        --exclude-keys-csv "$TRUTH" --blind-exclude-csv "$TRUTH" \
        --inst-pool 0,1,2,3 --ce-jitter 4.0 --slate-k 24 --batch-mols 2 --micro-mols 1 \
        --steps-per-fold "$steps" --eval-every 300 --lr 1.5e-5 --parent-kl 0.15 \
        --dev-hard-k 48 --dev-sparse-k 24 --sel-p2s-weight 0.70
}

gpu0() {
    run_fm 0 r316 soup50 1500
    run_fm 0 long10 v15 1200
}

gpu1() {
    run_fm 1 long11 hard16 1800
    run_fm 1 npspec soup50 1500
    # WS59 pins the five V20 parents. The reader verifies the roster in v21_pack.
    run_trainer 1 train_v215_isocross_xxl_sparse.py \
        --init-dir "$BASE/runs/v20_isocross_xxl_polish" --out-dir "$IOUT" \
        --parent-sha256 0=0c82ab3655efa54035a54cc25f3931ab988bfde628fbcd699f20127300c53e6b \
        --parent-sha256 1=90648a83951bd93d27082e75f458e1f4a03b79285946385f1a38f7c7e51897e2 \
        --parent-sha256 2=4af4d4841d602625bcbf6f9071c43566a1bc3b26bb02bf1dd03584ebdc44cdc3 \
        --parent-sha256 3=c70d32d1cecc2c9ad8a1aba6025467b60ebe247737520b26c417c0b51001660a \
        --parent-sha256 4=21650b5043e6c6db070b188cc0e56faea82574abdb06f92067b4edf6eab9ca26 \
        --epochs 4 --steps-per-epoch 1000 --batch-size 4 --lr 3e-5 --warmup-steps 100 \
        --parent-l2 1e-3 --slate-k 80 --mass-distractor-frac 0.25 --peak-drop-prob 0.05
}

case "$mode" in
    plan|audit)
        gpu0
        gpu1
        ;;
    train)
        for path in "$OUT" "$IOUT"; do
            if [[ -e "$path" || -L "$path" ]]; then
                echo "Refusing to overwrite $path" >&2
                exit 1
            fi
        done
        mkdir "$OUT"
        echo "WS64 logs in $OUT/gpu{0,1}.log"
        gpu0 >"$OUT/gpu0.log" 2>&1 &
        p0=$!
        gpu1 >"$OUT/gpu1.log" 2>&1 &
        p1=$!
        status=0
        wait "$p0" || { echo "GPU 0 failed. See $OUT/gpu0.log" >&2; status=1; }
        wait "$p1" || { echo "GPU 1 failed. See $OUT/gpu1.log" >&2; status=1; }
        exit "$status"
        ;;
    *) echo "Usage: bash train_reranker.sh {plan|audit|train}" >&2; exit 2 ;;
esac
