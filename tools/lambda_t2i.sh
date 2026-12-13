#!/usr/bin/env bash
# Yandex Text-to-Image (T2I-1M) run (weeks 3-5) on a Lambda Cloud GPU instance: learned stopping when the queries
# (text embeddings) come from a different distribution than the base (image embeddings).
#   ssh ubuntu@<instance-ip>
#   git clone -b t2i-learned-stopping https://github.com/arrxy/graph-ann graph-ann-t2i && cd graph-ann-t2i
#   tmux new -s t2i              # keeps running if the SSH connection drops (reattach: tmux attach -t t2i)
#   bash tools/lambda_t2i.sh 2>&1 | tee ~/t2i_run.log
# Results: ~/ann_project/runs/t2i/t2i_results.zip (copy it home with scp, see the end of this script).
# Safe to start while another run (e.g. DBpedia) is still going: it downloads the data, then waits until no other
# run is active before using the CPU or GPU, so that run's live timing stays clean and the GPU memory is free.
set -euo pipefail
export ANN_ROOT="${ANN_ROOT:-$HOME/ann_project}" ANN_REPO="$(cd "$(dirname "$0")/.." && pwd)"
export ANN_MAX_TRAIN_Q="${ANN_MAX_TRAIN_Q:-0}"     # 200 GB RAM: all 40k train queries (Colab: 20k)
cd "$ANN_REPO"

echo "== 1. system packages (graph builders link against these)"
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq update
sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y cmake g++ wget libboost-program-options-dev libboost-dev \
    libaio-dev libgoogle-perftools-dev libmkl-full-dev libopenblas-dev python3-venv python3-dev > /dev/null

echo "== 2. Python environment (reuses the GIST1M / DBpedia runs' venv if it exists)"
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

echo "== 3a. download T2I: first 1M image vectors, 1k public + 50k learn text queries (~0.85 GB; network only)"
python tools/prepare_t2i_data.py --root "$ANN_ROOT" --download-only

echo "== waiting for other runs to finish (keeps their live timing clean and the GPU free)"
others() { pgrep -f "lambda_(dbpedia|gist|transfer)\.sh|python.* -m papermill|prepare_(dbpedia|gist)_data\.py" > /dev/null; }
if others; then
    echo "   another run is active ($(date '+%H:%M')); checking every minute"
    while others; do sleep 60; done
    echo "   free at $(date '+%H:%M')"
fi

echo "== 3b. MIPS-to-L2 reduction, splits, exact inner-product ground truth, exact 200-NN graph (GPU)"
python tools/prepare_t2i_data.py --root "$ANN_ROOT"

echo "== 4. weeks 3, 4, 5 on T2I (resumable: rerun this script after an interruption)"
mkdir -p "$ANN_ROOT/runs/t2i"
python -m papermill t2i_run.ipynb "$ANN_ROOT/runs/t2i/t2i_run.ipynb" -k python3 --log-output --cwd "$ANN_REPO"

echo "== 5. matched-recall speedups and the per-query difficulty spread next to the other datasets"
for ds in t2i gist dbpedia; do
    [ -f "$ANN_ROOT/results/week5_$ds/lean_latency_summary.csv" ] && \
        python tools/matched_recall.py --ds "$ds" --results "$ANN_ROOT/results" | tail -n 4
done
python tools/difficulty_spread.py --root "$ANN_ROOT" --results "$ANN_ROOT/results"
cp "$ANN_ROOT/data/t2i/meta.json" "$ANN_ROOT/results/week5_t2i/t2i_data_meta.json"
(cd "$ANN_ROOT" && python - <<'EOF'
import glob, os, zipfile
z = zipfile.ZipFile('runs/t2i/t2i_results.zip', 'a', zipfile.ZIP_DEFLATED)
have = set(z.namelist())
for f in sorted(glob.glob('results/difficulty_spread/*') + glob.glob('results/week5_*/matched_recall.csv')
                + ['results/week5_t2i/t2i_data_meta.json']):
    if os.path.isfile(f) and f not in have:
        z.write(f)
z.close(); print('zip:', os.path.getsize('runs/t2i/t2i_results.zip') // 2**20, 'MB')
EOF
)

echo "== done. On your Mac:"
echo "   scp ubuntu@<instance-ip>:$ANN_ROOT/runs/t2i/t2i_results.zip ~/Downloads/"
