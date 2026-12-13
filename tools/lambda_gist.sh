#!/usr/bin/env bash
# GIST1M run (weeks 3-5) on a Lambda Cloud GPU instance, no Google Drive needed.
#   ssh ubuntu@<instance-ip>
#   git clone -b gist1m-learned-stopping https://github.com/arrxy/graph-ann && cd graph-ann
#   tmux new -s gist            # keeps running if the SSH connection drops (reattach: tmux attach -t gist)
#   bash tools/lambda_gist.sh 2>&1 | tee ~/gist_run.log
# Results: ~/ann_project/runs/gist/gist_results.zip (copy it home with scp, see the end of this script).
set -euo pipefail
export ANN_ROOT="${ANN_ROOT:-$HOME/ann_project}" ANN_REPO="$(cd "$(dirname "$0")/.." && pwd)"
export ANN_MAX_TRAIN_Q="${ANN_MAX_TRAIN_Q:-0}"     # 200 GB RAM: use all 40k GIST1M train queries (Colab: 20k)
cd "$ANN_REPO"

echo "== 1. system packages (graph builders link against these)"
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cmake g++ wget libboost-program-options-dev libboost-dev \
    libaio-dev libgoogle-perftools-dev libmkl-full-dev libopenblas-dev python3-venv python3-dev > /dev/null

echo "== 2. Python environment (reuses Lambda Stack's PyTorch if present, else installs it)"
[ -x "$HOME/gistenv/bin/pip" ] || { rm -rf "$HOME/gistenv"; python3 -m venv --system-site-packages "$HOME/gistenv"; }
source "$HOME/gistenv/bin/activate"
pip install -q --upgrade pip
pip install -q faiss-cpu pybind11 lightgbm pandas matplotlib scipy papermill ipykernel nbconvert gdown
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || { echo "nvidia-smi failed: no NVIDIA driver on this instance"; exit 1; }
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    # pick the newest PyTorch CUDA build the installed driver supports (PyPI's default build can be too new)
    CUDA_DRV=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+')
    case "$CUDA_DRV" in 13.*|12.[89]*) CU=cu128;; 12.[67]*) CU=cu126;; 12.[45]*) CU=cu124;; *) CU=cu121;; esac
    echo "driver supports CUDA $CUDA_DRV: installing PyTorch $CU"
    pip uninstall -q -y torch 2>/dev/null || true
    pip install -q torch --index-url "https://download.pytorch.org/whl/$CU"
fi
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to PyTorch'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
python -m ipykernel install --user --name python3 > /dev/null

echo "== 3. GIST1M week-1 artifacts (download, splits, ground truth, Li et al. index)"
python tools/prepare_gist_data.py --root "$ANN_ROOT"

echo "== 4. weeks 3, 4, 5 on GIST1M (resumable: rerun this script after an interruption)"
mkdir -p "$ANN_ROOT/runs/gist"
python -m papermill gist_run.ipynb "$ANN_ROOT/runs/gist/gist_run.ipynb" -k python3 --log-output --cwd "$ANN_REPO"

echo "== done. On your Mac:"
echo "   scp ubuntu@<instance-ip>:$ANN_ROOT/runs/gist/gist_results.zip ~/Downloads/"
