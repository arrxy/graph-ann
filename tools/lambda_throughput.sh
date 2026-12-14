#!/usr/bin/env bash
# Learned stopping under multi-threaded, batched search (tools/thread_scaling.py) on the Lambda box that ran the
# GIST1M (and DBpedia) runs: throughput and tail latency at 1, 4, 8, 16, 30 threads, MLP rules vs fixed width at
# equal recall, on GIST1M, DBpedia (if its week-5 results exist) and SIFT1M (graphs rebuilt here).
#   ssh ubuntu@<instance-ip>
#   git clone -b batched-throughput https://github.com/arrxy/graph-ann ~/graph-ann-throughput && cd ~/graph-ann-throughput
#   tmux new -s tp                # reattach: tmux attach -t tp
#   bash tools/lambda_throughput.sh 2>&1 | tee ~/throughput.log
# Safe to start while another run is going: it downloads SIFT1M, then waits until no other run is active and the
# box is idle before it builds or times anything (thread-scaling numbers need an idle machine).
# About 3.5 to 4 h with DBpedia, 2.5 h without. Output: ~/ann_project/runs/throughput/throughput_results.zip
set -euo pipefail
export ANN_ROOT="${ANN_ROOT:-$HOME/ann_project}" ANN_REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ANN_REPO"
source "$HOME/gistenv/bin/activate"
pip install -q pybind11 huggingface_hub faiss-cpu pandas matplotlib

echo "== 1. SIFT1M data and model (network only)"
python tools/prepare_sift_graphs.py --root "$ANN_ROOT" --download-only

wait_idle() {   # no other experiment running and 1-min load below 1.5, three checks in a row a minute apart
  [ "${ANN_SKIP_WAIT:-0}" = 1 ] && { echo "   ANN_SKIP_WAIT=1: not waiting"; return; }
  local ok=0
  while [ "$ok" -lt 3 ]; do
    if pgrep -f "python.* -m papermill|lambda_(gist|dbpedia|transfer)\.sh|prepare_(gist|dbpedia)_data\.py" > /dev/null \
       || awk '{exit !($1 > 1.5)}' /proc/loadavg; then
      ok=0; echo "   $(date +%H:%M) busy (load $(cut -d' ' -f1 /proc/loadavg)), checking again in 2 min"; sleep 120
    else
      ok=$((ok + 1)); echo "   $(date +%H:%M) idle check $ok/3 (load $(cut -d' ' -f1 /proc/loadavg))"; [ "$ok" -lt 3 ] && sleep 60
    fi
  done
}
echo "== waiting for other runs to finish and the box to go idle"
wait_idle

echo "== 2. SIFT1M graphs (HNSW, Vamana, NSG with the week-3 settings; about 30-40 min)"
python tools/prepare_sift_graphs.py --root "$ANN_ROOT"

echo "== 3. thread scaling (resumable: rerun this script after an interruption)"
wait_idle
python tools/thread_scaling.py --root "$ANN_ROOT"

mkdir -p "$ANN_ROOT/runs/throughput"
cp ~/throughput.log "$ANN_ROOT/runs/throughput/" 2>/dev/null || true
rm -f "$ANN_ROOT/runs/throughput/throughput_results.zip"
python -m zipfile -c "$ANN_ROOT/runs/throughput/throughput_results.zip" results/throughput "$ANN_ROOT/runs/throughput/throughput.log"
echo "== done. On your Mac:"
echo "   scp ubuntu@<instance-ip>:$ANN_ROOT/runs/throughput/throughput_results.zip ~/Downloads/"
