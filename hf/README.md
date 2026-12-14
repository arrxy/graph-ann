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
  - GIST1M
  - KShivendu/dbpedia-entities-openai-1M
  - Yandex Text-to-Image-1B
metrics:
  - recall
---

# Learned early stopping for graph ANN search (SIFT1M, GIST1M, DBpedia-OpenAI-1M, Yandex T2I)

Small models that decide **when a graph-based nearest-neighbour search can stop**. At every checkpoint
(each 128 base-layer distance evaluations) they read 24 cheap search-state features and predict how many more
of the true top-k neighbours the search will find in the next 128 and 512 evaluations. The search stops at the
first checkpoint where that predicted gain falls below a threshold τ that was calibrated to hit a target recall.

Course project for NYU CS-GY 6913 (replication of Li et al., SIGMOD 2020, *Improving Approximate Nearest Neighbor
Search through Learned Adaptive Early Termination*, extended with Transformer → MLP distillation, transfer across
graph types, three more datasets and SIFT1M → GIST1M transfer). Code, notebooks and full results:
<https://github.com/arrxy/graph-ann>.

## Layout

Models live under `{dataset}/{kdir}/{model}/{train_set}/`, with the frozen thresholds of each folder in
`{dataset}/{kdir}/calib_*.json`.

| `dataset` | Data | `kdir` | `train_set` |
|---|---|---|---|
| `sift` | SIFT1M, 128-d, L2 | `k100` | `pooled` + the six graph-transfer sets |
| `gist` | GIST1M, 960-d, L2 | `k1`, `k10`, `k100`; `k100_nobeam`; `k100_xsift`, `k100_xsift_renorm` | `pooled` |
| `dbpedia` | DBpedia entities, OpenAI ada-002, 1536-d, unit-normalised (L2 = cosine order) | `k1`, `k10`, `k100` | `pooled` |
| `t2i` | Yandex Text-to-Image, first 1M image embeddings (200-d), **text** queries; exact MIPS → L2 reduction to 201-d | `k1`, `k10`, `k100` | `pooled` |

Variants:

- `gist/k100_nobeam`: the GIST1M k = 100 models trained without the two beam-dependent features (`frontier_size`,
  `r_frontier_min` are zeroed; in `mlp.bin` their 1/std is 0), so they behave the same at any beam width.
- `gist/k100_xsift`: the SIFT1M `sift/k100/{mlp_distilled,mlp_sup}/pooled` weights unchanged, with SIFT1M feature
  normalisation; only τ is recalibrated on GIST1M (5k cal queries). `k100_xsift_renorm`: same weights, mean / std
  recomputed on unlabelled GIST1M training traces. These folders hold `mlp.bin` (weights + normalisation),
  `sift_config.json` (the source config) and `meta.json` (provenance); their thresholds are the `theta` column of
  `results/week5_gist_xsift*/operating_points.csv`.

## Models

| `model` | What it is | Files | Size |
|---|---|---|---|
| `teacher` | Transformer over the last 8 checkpoints of the query (4 layers, d_model 128, 4 heads, FF 256, pre-norm), 534,658 params | `teacher.pt`, `config.json` | ~2 MB |
| `mlp_distilled` | **Recommended.** MLP 24 → 32 → 16 → 2 (1,362 params), distilled from the teacher | `mlp.pt`, `mlp.bin`, `config.json` | ~6 KB |
| `mlp_sup` | Same MLP trained on the labels directly (ablation) | `mlp.pt`, `mlp.bin`, `config.json` | ~6 KB |
| `lgbm_gain` | LightGBM, one model per horizon | `model_h128.txt`, `model_h512.txt` | |
| `darth_recall` | LightGBM predicting the current recall (DARTH-style baseline) | `model.txt` | |
| `li_budget` | Li et al. baseline: LightGBM on features + query vector at ≥ 1,260 evals, predicts log2 evals to the first true neighbour | `model.txt`, `config.json` | |
| `lgbm_retarget` | As `li_budget`, retargeted to evals until 95 % of the top-k is found (k ≥ 10 only) | `model.txt`, `config.json` | |
| `baseline_fixed_budget`, `baseline_patience` | Non-learned baselines (thresholds only) | `calib.json` | |

For SIFT1M, `train_set` is `pooled` (HNSW + Vamana + NSG traces), or, for the transfer study, one graph (`hnsw`,
`vamana`, `nsg`) or two (`vamana+nsg`, `hnsw+nsg`, `hnsw+vamana`; the held-out graph is the transfer target).
The other datasets have `pooled` only.

`config.json` holds the feature transform codes and the training-set mean / std; `mlp.bin` packs the same
normalisation with the weights for the dependency-free C++ header `cpp/mlp_student.hpp`. `calib.json` (and the
combined `{dataset}/{kdir}/calib_*.json`) hold the frozen thresholds:
`thresholds[train_set][policy][target_graph]["0.95" | "0.99"] = {tau, cal_recall, cal_ndis, met_on_cal}`.
Thresholds are specific to the dataset, k and graph: reuse a model elsewhere only after recalibrating τ.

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

ds = 'gist/k10'                                              # {dataset}/{kdir}
mlp = load_mlp(f'{root}/{ds}/mlp_distilled/pooled')          # also loads mlp.bin-only folders (k100_xsift*)
calib = json.load(open(glob.glob(f'{root}/{ds}/calib_*.json')[0]))
tau = calib['thresholds']['pooled']['mlp_distilled_2h']['hnsw']['0.95']['tau']   # train set, policy, graph, target
# in the search loop, at each checkpoint, with raw = float32 [1, 24]:
#     if n_res >= k and stop_score(mlp.predict_raw(raw))[0] < tau: break
```

C++ (about 1.2 µs per call on a 2.2 GHz Xeon, matches PyTorch to 5e-7):

```cpp
#include "mlp_student.hpp"
MlpStudent mlp; mlp.load("gist/k10/mlp_distilled/pooled/mlp.bin");
if (n_res >= k && mlp.should_stop(raw, tau)) break;
```

## Training data

**SIFT1M** (1M base vectors, 128-d), k = 100. Traces come from one shared instrumented best-first traversal
(beam 2048, cap 8,192 base-layer evaluations) over three graphs: HNSW (M = 16, efConstruction = 500), Vamana
(DiskANN) and NSG. Training queries are drawn from the SIFT learn set; separate val (early stopping), cal (threshold
calibration) and test (the 10k official queries) splits. Label: fraction of the true top-100 newly found within the
next H ∈ {128, 512} evaluations, masked where the work cap cuts the horizon off.

Training: AdamW, lr 3e-3, batch 2048, 2M sampled checkpoints per epoch, early stopping (patience 5); the teacher's
training-split targets for distillation are 5-fold out-of-fold predictions. LightGBM: lr 0.05, 63 leaves, 3M rows.

**GIST1M, DBpedia-OpenAI-1M, T2I** (k = 1, 10, 100): same traversal and features, beam 2048, cap 65,536
evaluations. HNSW built with current Faiss (M = 16), NSG on an exact or EFANNA kNN graph with the NSG authors' GIST1M
settings (L 60, R 70, C 500), Vamana as for SIFT1M. GIST1M uses 40k training queries from the learn set; DBpedia
holds out a 50k learn pool (40k train / 5k val / 5k cal) and 1k test queries from the 1M entities (seed 2026);
T2I uses the first 50k official learn text queries and the first 1k public text queries as test, so the queries
come from a different distribution (text) than the base (images). Same training recipe as SIFT1M.

## Results: SIFT1M, k = 100 (test, pooled models, mean base-layer distance evaluations at the target recall)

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

### All datasets: distilled MLP vs a fixed evaluation budget

Distance-evaluation reduction (fixed budget / MLP, offline replay on the test queries, range over HNSW / Vamana /
NSG; `results/{ds}_k{k}_test_operating_points.csv`) and live latency speedup over fixed beam width at matched
recall (single thread, range over graphs and targets 0.95 / 0.99, median in brackets;
`results/week5*/matched_recall.csv`):

| dataset | k | evals saved @ 0.95 | evals saved @ 0.99 | live speedup at matched recall |
|---|---|---|---|---|
| SIFT1M | 100 | 1.14–1.16× | 1.27–1.31× | 0.65–1.06× (0.69) |
| GIST1M | 1 | 1.42–1.52× | 1.53–1.67× | 1.06–1.43× (1.22) |
| GIST1M | 10 | 1.24–1.25× | 1.34–1.41× | 1.00–1.12× (1.08) |
| GIST1M | 100 | 1.16–1.18× | 1.00–1.29× | 0.90–1.03× (0.96) |
| DBpedia | 1 | 1.44–1.61× | 1.80–2.03× | 1.19–1.72× (1.31) |
| DBpedia | 10 | 1.26–1.32× | 1.45–1.52× | 1.04–1.24× (1.07) |
| DBpedia | 100 | 1.15–1.21× | 1.35–1.42× | 1.00–1.68× (1.02) |
| T2I | 1 | 1.58–1.63× | 1.74–1.91× | 1.02–1.90× (1.39) |
| T2I | 10 | 1.43–1.45× | 1.68–1.94× | 0.96–1.46× (1.11) |
| T2I | 100 | 1.25–1.30× | 1.47–1.50× | 0.77–1.02× (0.89) |

The gain is largest at small k and on datasets where query difficulty varies most (T2I's out-of-distribution text
queries, DBpedia); at k = 100 a well-tuned fixed width is hard to beat once the cost of computing features is
counted. Test recall is within about ±0.01 of the target (a few k = 1 / T2I cells land 0.005–0.009 below it).
SIFT1M → GIST1M transfer (`gist/k100_xsift`): frozen SIFT1M thresholds stop far too early (recall 0.67–0.90 at the
0.95 target), but with τ recalibrated on GIST1M the SIFT1M MLP needs only 2–8 % more evaluations than the
GIST1M-trained one (`results/transfer_sift_gist/README.md`).

## Limitations

- Each folder is trained and calibrated for one dataset, one k and this traversal (beam 2048, checkpoint every 128
  evals). Other datasets, k, or search implementations need at least recalibration of τ, and usually new traces.
- Absolute-distance features (`d_k`, `d_entry`) shift with the data scale, which is why the SIFT1M normalisation
  must be kept (`k100_xsift`) or the model retrained, not just renormalised (`k100_xsift_renorm` is much worse).
- τ is calibrated per target graph; reusing another graph's τ ("frozen" transfer) can miss the recall target.
- Thresholds guarantee the *mean* recall on the calibration split, not per-query recall: a share of queries ends
  below the target.
- Savings are counted in distance evaluations; wall-clock gains depend on how cheaply the 24 features are computed.

## Citation

Li, C., Zhang, M., Andersen, D. G., He, Y. *Improving Approximate Nearest Neighbor Search through Learned Adaptive
Early Termination.* SIGMOD 2020.
