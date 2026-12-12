# Checkpoint trace schema (week 3 writes, week 4 reads)

One shard per (dataset, graph, k, split) on Drive:

    MyDrive/ann_project/traces/week3/{ds}/{graph}/k{k}/{split}.npz   (np.savez_compressed)
    MyDrive/ann_project/traces/week3/{ds}/{graph}/k{k}/{split}.json  (metadata)

`graph` is `hnsw`, `vamana` or `nsg`; `split` is `train`, `val`, `cal` or `test`.

## Per-checkpoint arrays (length N)

Rows are grouped by query in split-manifest order and ascending within a query. Checkpoint c is the first
completed expansion after the base-layer distance-evaluation count reaches 128·c.

| Array | dtype | Meaning |
|---|---|---|
| `qrow` | int32 | row of the query in the split manifest and ground-truth files (query i = manifest row i) |
| `ckpt` | int16 | checkpoint index (`ndis // 128`) |
| `ndis` | int32 | base-layer distance evaluations so far |
| `n_hit` | int16 | exact top-k neighbours (by id) in the current top-k |
| `n_res` | int16 | results currently held, capped at k |
| `feats` | float32 [N, 24] | raw features, order below |

## Per-query arrays (length Q)

| Array | dtype | Meaning |
|---|---|---|
| `q_start`, `q_len` | int64, int32 | first row and number of checkpoints |
| `q_end_reason` | int8 | 0 frontier exhausted, 1 work cap |
| `q_final_ndis`, `q_final_hit` | int32, int16 | state when the search ended |
| `q_upper_ndis` | int32 | HNSW upper-layer descent evaluations (0 for flat graphs) |
| `disc` | int32 [Q, k] | base-layer evaluation count at which the r-th exact neighbour was first evaluated, −1 if never |

Metadata JSON: `dataset, graph, k, split, stride (128), cap, beam_L, feature_names, entry_point, graph_file`, build parameters.
Current SIFT1M settings: beam L = 2048, cap = 8192 base-layer evaluations.

## Features (raw; week 4 transforms and normalises)

Distances are squared L2. "kth" is the current kth result distance (the worst held result while fewer than k
are held); ratio denominators are protected as `d_k + 1e-6 · d_entry`.

| # | Name | Definition |
|---|---|---|
| 0 | `ndis` | base-layer evaluations |
| 1 | `n_expansions` | nodes expanded |
| 2 | `frontier_size` | unexpanded candidates in the beam |
| 3 | `evals_since_change` | evaluations since the top-k last changed |
| 4 | `k` | k |
| 5 | `r_d1` | closest result / kth |
| 6–8 | `r_dq1`, `r_dq2`, `r_dq3` | results at ranks ceil(k/4), ceil(k/2), ceil(3k/4) / kth |
| 9 | `r_frontier_min` | closest unexpanded candidate / kth (0 when the frontier is empty) |
| 10 | `r_entry` | entry node / kth |
| 11 | `d_k` | kth distance |
| 12 | `d_entry` | entry distance |
| 13 | `n_insertions` | cumulative top-k insertions |
| 14 | `evals_per_expansion` | ndis / n_expansions |
| 15–17 | `dk_change_l{1,2,4}` | d_k(t) / d_k(t − lag) − 1 (0 if the lag is missing or d_k at the lag is 0) |
| 18–20 | `turnover_l{1,2,4}` | fraction of current top-k ids absent from the top-k at the lag (0 if missing) |
| 21–23 | `missing_l{1,2,4}` | 1 if the checkpoint `lag` steps back does not exist |

## Labels (computed in week 4)

y_H(q, t) = (hits(t + H) − hits(t)) / k for H ∈ {128, 512}, with hits(t) = #{r : 0 ≤ disc[q, r] ≤ t}.
A head is masked when t + H passes the end of a search that stopped at the cap; after frontier exhaustion the
hit count stays at its final value. `week4_models.ipynb` was checked against `src/graph_io.py:gain_labels` on
gtrace output (identical labels and masks, for both exhausted and capped searches).
