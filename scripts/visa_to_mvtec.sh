#!/usr/bin/env bash
# Run from anywhere. Resolve input paths against the caller's directory.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: bash scripts/visa_to_mvtec.sh DATA_ROOT CLIP_FILE NEW_RUN_DIR" >&2
    exit 2
fi
data=$(realpath "$1")
weights=$(realpath "$2")
run=$(realpath -m "$3")
cd "$(dirname "$0")/.."
[[ -f "$weights" ]] || { echo "Missing CLIP checkpoint: $weights" >&2; exit 1; }
python data.py "$data" visa
python data.py "$data" mvtec
python train.py --train_data_path "$data" --pretrained_path "$weights" --save_path "$run"
ckpt="$run/best_stage2.pth"
if [[ ! -f "$ckpt" ]]; then
    echo 'Stage II did not start before the epoch limit. Evaluating Stage I.' >&2
    ckpt="$run/best_stage1.pth"
fi
for fusion in text paper; do
    python evaluate.py --checkpoint "$ckpt" --weights "$weights" \
        --source-root "$data" --target-root "$data" --target mvtec \
        --output "$run/mvtec_$fusion" --fusion "$fusion"
done
