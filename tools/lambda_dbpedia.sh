#!/usr/bin/env bash
# DBpedia-OpenAI-1M run (weeks 3-5) on a Lambda Cloud GPU instance, no Google Drive needed.
#   ssh ubuntu@<instance-ip>
#   git clone -b dbpedia-learned-stopping https://github.com/arrxy/graph-ann graph-ann-dbpedia && cd graph-ann-dbpedia
#   tmux new -s dbpedia          # keeps running if the SSH connection drops (reattach: tmux attach -t dbpedia)
#   bash tools/lambda_dbpedia.sh 2>&1 | tee ~/dbpedia_run.log
# Results: ~/ann_project/runs/dbpedia/dbpedia_results.zip (copy it home with scp, see the end of this script).
# Safe to start while another run (e.g. the GIST1M transfer run) is still going: it downloads the data, then waits
# until no other papermill run is active before using the CPU or GPU, so that run's live timing stays clean.
set -euo pipefail
export ANN_ROOT="${ANN_ROOT:-$HOME/ann_project}" ANN_REPO="$(cd "$(dirname "$0")/.." && pwd)"
export ANN_MAX_TRAIN_Q="${ANN_MAX_TRAIN_Q:-0}"     # 200 GB RAM: all 40k train queries (Colab: 20k)
cd "$ANN_REPO"

echo "== 1. system packages (graph builders link against these)"
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cmake g++ wget libboost-program-options-dev libboost-dev \
    libaio-dev libgoogle-perftools-dev libmkl-full-dev libopenblas-dev python3-venv python3-dev > /dev/null

echo "== 2. Python environment (reuses the GIST1M run's venv if it exists)"
VENV="$HOME/gistenv"
[ -x "$VENV/bin/pip" ] || { rm -rf "$VENV"; python3 -m venv --system-site-packages "$VENV"; }
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q faiss-cpu pybind11 lightgbm pandas matplotlib scipy papermill ipykernel nbconvert gdown huggingface_hub pyarrow
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || { echo "nvidia-smi failed: no NVIDIA driver on this instance"; exit 1; }
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    CUDA_DRV=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+')
    case "$CUDA_DRV" in 13.*|12.[89]*) CU=cu128;; 12.[67]*) CU=cu126;; 12.[45]*) CU=cu124;; *) CU=cu121;; esac
    echo "driver supports CUDA $CUDA_DRV: installing PyTorch $CU"
    pip uninstall -q -y torch 2>/dev/null || true
    pip install -q torch --index-url "https://download.pytorch.org/whl/$CU"
fi
python -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to PyTorch'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
python -m ipykernel install --user --name python3 > /dev/null

echo "== 3a. download DBpedia-OpenAI-1M (Hugging Face parquet, ~6 GB; network only)"
python tools/prepare_dbpedia_data.py --root "$ANN_ROOT" --download-only

echo "== waiting for other papermill runs to finish (keeps their live timing clean)"
while pgrep -f "python.* -m papermill" > /dev/null; do sleep 60; done

echo "== 3b. normalize, hold out queries, splits, exact ground truth, exact 200-NN graph (GPU)"
python tools/prepare_dbpedia_data.py --root "$ANN_ROOT"

echo "== 4. weeks 3, 4, 5 on DBpedia (resumable: rerun this script after an interruption)"
mkdir -p "$ANN_ROOT/runs/dbpedia"
python -m papermill dbpedia_run.ipynb "$ANN_ROOT/runs/dbpedia/dbpedia_run.ipynb" -k python3 --log-output --cwd "$ANN_REPO"

echo "== done. On your Mac:"
echo "   scp ubuntu@<instance-ip>:$ANN_ROOT/runs/dbpedia/dbpedia_results.zip ~/Downloads/"
