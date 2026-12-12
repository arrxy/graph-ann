---
license: mit
library_name: pytorch
tags:
  - approximate-nearest-neighbor-search
  - graph-ann
  - hnsw
  - early-termination
  - knowledge-distillation
  - lightgbm
datasets:
  - SIFT1M
metrics:
  - recall
---

# Learned early stopping for graph ANN search (SIFT1M, k = 100)

Small models that decide **when a graph-based nearest-neighbour search can stop**. At every checkpoint
(each 128 base-layer distance evaluations) they read 24 cheap search-state features and predict how many more
of the true top-100 neighbours the search will find in the next 128 and 512 evaluations. The search stops at the
first checkpoint where that predicted gain falls below a threshold τ that was calibrated to hit a target recall.

Course project for NYU CS-GY 6913 (replication of Li et al., SIGMOD 2020, *Improving Approximate Nearest Neighbor
Search through Learned Adaptive Early Termination*, extended with Transformer → MLP distillation and transfer across
graph types). Code, notebooks and full results: <https://github.com/arrxy/graph-ann>.

## Models

All under `sift/k100/{model}/{train_set}/`.

| `model` | What it is | Files | Size |
|---|---|---|---|
| `teacher` | Transformer over the last 8 checkpoints of the query (4 layers, d_model 128, 4 heads, FF 256, pre-norm), 534,658 params | `teacher.pt`, `config.json` | ~2 MB |
| `mlp_distilled` | **Recommended.** MLP 24 → 32 → 16 → 2 (1,362 params), distilled from the teacher | `mlp.pt`, `mlp.bin`, `config.json` | ~6 KB |
| `mlp_sup` | Same MLP trained on the labels directly (ablation) | `mlp.pt`, `mlp.bin`, `config.json` | ~6 KB |
| `lgbm_gain` | LightGBM, one model per horizon | `model_h128.txt`, `model_h512.txt` | |
| `darth_recall` | LightGBM predicting the current recall (DARTH-style baseline) | `model.txt` | |
| `li_budget` | Li et al. baseline: LightGBM on features + query vector at ≥ 1,260 evals, predicts log2 evals to the first true neighbour | `model.txt`, `config.json` | |
| `lgbm_retarget` | As `li_budget`, retargeted to evals until 95 % of the top-k is found | `model.txt`, `config.json` | |
| `baseline_fixed_budget`, `baseline_patience` | Non-learned baselines (thresholds only) | `calib.json` | |

`train_set` is `pooled` (HNSW + Vamana + NSG traces), or, for the transfer study, one graph (`hnsw`, `vamana`, `nsg`)
or two (`vamana+nsg`, `hnsw+nsg`, `hnsw+vamana`; the held-out graph is the transfer target).

`config.json` holds the feature transform codes and the training-set mean / std; `mlp.bin` packs the same
normalisation with the weights for the dependency-free C++ header `cpp/mlp_student.hpp`. `calib.json` (and the
combined `sift/k100/calib_*.json`) hold the frozen thresholds:
`thresholds[train_set][policy][target_graph]["0.95" | "0.99"] = {tau, cal_recall, cal_ndis, met_on_cal}`.

## Inputs

24 raw features from the search state, in the order of `docs/trace_schema.md`: elapsed work (`ndis`,
expansions, frontier size, evals since the top-k last changed, k), distance ratios to the current k-th result,
absolute scales, insertion counts, and k-th-distance change, result turnover and missing-history flags at lags 1, 2
and 4 checkpoints. The models apply `log1p` / `log` transforms and z-normalisation themselves (see `modeling.py`).

## Usage

```python
from huggingface_hub import snapshot_download
import sys; root = snapshot_download('ar10067/graph-ann-learned-stopping'); sys.path.insert(0, root)
from modeling import load_mlp, stop_score
import glob, json

mlp = load_mlp(f'{root}/sift/k100/mlp_distilled/pooled')
calib = json.load(open(glob.glob(f'{root}/sift/k100/calib_*.json')[0]))
tau = calib['thresholds']['pooled']['mlp_distilled_2h']['hnsw']['0.95']['tau']   # train set, policy, graph, target
# in the search loop, at each checkpoint, with raw = float32 [1, 24]:
#     if n_res >= k and stop_score(mlp.predict_raw(raw))[0] < tau: break
```

C++ (about 1.2 µs per call on a 2.2 GHz Xeon, matches PyTorch to 5e-7):

```cpp
#include "mlp_student.hpp"
MlpStudent mlp; mlp.load("sift/k100/mlp_distilled/pooled/mlp.bin");
if (n_res >= k && mlp.should_stop(raw, tau)) break;
```

## Training data

SIFT1M (1M base vectors, 128-d), k = 100. Traces come from one shared instrumented best-first traversal
(beam 2048, cap 8,192 base-layer evaluations) over three graphs: HNSW (M = 16, efConstruction = 500), Vamana
(DiskANN) and NSG. Training queries are drawn from the SIFT learn set; separate val (early stopping), cal (threshold
calibration) and test (the 10k official queries) splits. Label: fraction of the true top-100 newly found within the
next H ∈ {128, 512} evaluations, masked where the work cap cuts the horizon off.

Training: AdamW, lr 3e-3, batch 2048, 2M sampled checkpoints per epoch, early stopping (patience 5); the teacher's
training-split targets for distillation are 5-fold out-of-fold predictions. LightGBM: lr 0.05, 63 leaves, 3M rows.

## Results (test, pooled models, mean base-layer distance evaluations at the target recall)

| Policy | HNSW 0.95 | Vamana 0.95 | NSG 0.95 | HNSW 0.99 | Vamana 0.99 | NSG 0.99 |
|---|---|---|---|---|---|---|
| fixed budget | 2431 | 2647 | 2413 | 4851 | 4843 | 4676 |
| patience | 2215 | 2391 | 2162 | 4032 | 4026 | 3775 |
| Li et al. budget | 4443 | 2871 | 2675 | 5642 | 5656 | 5548 |
| DARTH-style recall | 2231 | 2391 | 2180 | 3857 | 3951 | 3684 |
| LightGBM gain | 2128 | 2302 | 2085 | 3752 | 3827 | 3590 |
| teacher | 2136 | 2300 | 2087 | 3847 | 3817 | 3560 |
| **MLP distilled** | **2128** | **2295** | **2081** | **3806** | **3804** | **3582** |

The distilled MLP saves 12–14 % of distance evaluations at 0.95 recall and 21–23 % at 0.99 versus a fixed budget,
matches the 535k-parameter teacher with 1,362 parameters, and runs in ~1 µs in C++. Thresholds were frozen on the
calibration split; test recall lands within ±0.001 of the target. Full tables in `results/` and in the GitHub repo
(`results/week4`, `results/week5`).

## Limitations

- Trained and evaluated only on SIFT1M with k = 100 and this traversal (beam 2048, checkpoint every 128 evals).
  Other datasets, k, or search implementations need new traces and at least recalibration of τ.
- τ is calibrated per target graph; reusing another graph's τ ("frozen" transfer) can miss the recall target.
- Thresholds guarantee the *mean* recall on the calibration split, not per-query recall: a share of queries ends
  below the target.
- Savings are counted in distance evaluations; wall-clock gains depend on how cheaply the 24 features are computed.

## Citation

Li, C., Zhang, M., Andersen, D. G., He, Y. *Improving Approximate Nearest Neighbor Search through Learned Adaptive
Early Termination.* SIGMOD 2020.
