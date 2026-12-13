#!/usr/bin/env bash
# Cross-dataset transfer on the Lambda box that ran tools/lambda_gist.sh (GIST1M traces already in ~/ann_project):
# SIFT1M-trained k=100 MLPs (from Hugging Face) evaluated on GIST1M without retraining, then week 5 at k=100.
#   tmux new -s xfer
#   cd ~/graph-ann && git pull && bash tools/lambda_transfer.sh 2>&1 | tee ~/transfer.log
# About 1 to 1.5 hours. Output: ~/ann_project/runs/gist/transfer_results.zip
set -euo pipefail
export ANN_ROOT="${ANN_ROOT:-$HOME/ann_project}" ANN_REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ANN_REPO"
source "$HOME/gistenv/bin/activate"
pip install -q huggingface_hub

echo "== 1/3 SIFT1M models -> GIST1M predictions"
python tools/transfer_sift_to_gist.py --root "$ANN_ROOT"

mkdir -p "$ANN_ROOT/runs/gist"
for v in xsift xsift_renorm; do
  echo "== week 5, features=$v (k=100, calibrated on GIST cal + live timing)"
  ANN_DS=gist ANN_KS=100 ANN_FEATURES=$v python -m papermill week5_evaluation.ipynb \
    "$ANN_ROOT/runs/gist/week5_$v.ipynb" -k python3 --log-output --cwd "$ANN_REPO"
done

cd "$ANN_ROOT"
rm -f runs/gist/transfer_results.zip
python -m zipfile -c runs/gist/transfer_results.zip results/transfer_sift_gist results/week5_gist_xsift results/week5_gist_xsift_renorm \
  runs/gist/week5_xsift.ipynb runs/gist/week5_xsift_renorm.ipynb
echo "== done. On your Mac:"
echo "   scp ubuntu@<instance-ip>:$ANN_ROOT/runs/gist/transfer_results.zip ~/Downloads/"
