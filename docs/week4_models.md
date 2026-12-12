# Week 4 model outputs (what week 5 reads)

Everything is on Drive under `MyDrive/ann_project/`.

## Models and predictions

    models/{ds}/k{k}/{model}/{train_set}/

* `model`: `teacher`, `mlp_distilled`, `mlp_sup`, `lgbm_gain`, `darth_recall`, `li_budget`, `lgbm_retarget` (k > 1),
  plus `baseline_fixed_budget` and `baseline_patience` (calibration only).
* `train_set`: `pooled` (all three graphs), and with `RUN_TRANSFER = True` also `hnsw`, `vamana`, `nsg`
  (in-domain) and `vamana+nsg`, `hnsw+nsg`, `hnsw+vamana` (leave-one-out, each with its own teacher).
* `preds_{graph}_{split}.npy`: float32, aligned row for row with the week-3 shard
  `traces/week3/{ds}/{graph}/k{k}/{split}.npz`, for every graph and for `val`, `cal`, `test`
  (`train` too for the neural models; the teacher's `train` predictions are out-of-fold).
  * gain models: [N, 2], predicted y_128 and y_512 (fraction of the k true neighbours newly found).
  * `darth_recall`: [N], predicted current recall r_q(t).
  * `li_budget`, `lgbm_retarget`: [N], predicted evaluations to reach the target (2^prediction), the same value on
    every row of a query from the prediction point (first checkpoint at ≥ 1,260 evaluations) on, NaN before it.
* weights: `teacher.pt`, `mlp.pt` + `mlp.bin` (C++), `model*.txt` (LightGBM); `config.json` holds the feature
  transform and normalisation.

## Calibration (frozen before test)

`models/{ds}/k{k}/calib_{train_sets}.json` (one file, with a SHA-256 of the thresholds) and a per-model copy in
`models/.../{model}/{train_set}/calib.json`:

    thresholds[train_set][policy][target_graph]["0.95" | "0.99"] = {tau, cal_recall, cal_ndis, met_on_cal}

Every policy is "stop at the first checkpoint (with n_res ≥ k) whose score is below τ":

| Policy | Score |
|---|---|
| `{model}_2h` | max(ŷ_128 / 128, ŷ_512 / 512) |
| `mlp_distilled_h128`, `mlp_distilled_h512` | ŷ_H / H (single-horizon ablation) |
| `darth_recall` | −r̂ (τ = −recall threshold) |
| `li_budget`, `lgbm_retarget` | −ndis / prediction after the prediction point (τ = −multiplier) |
| `fixed_budget` | −ndis |
| `patience` | −evals_since_change |

Thresholds are calibrated per target graph on that graph's calibration split. For the "frozen source-side"
transfer variant use the thresholds of a source graph, or recompute from the cal predictions.

## C++ student

`src/mlp_student.hpp` (also written to `bin/week4/` by the notebook): header only, allocation free.

    MlpStudent mlp; mlp.load("models/sift/k100/mlp_distilled/pooled/mlp.bin");
    // at each checkpoint, after filling raw[24] in the schema order:
    if (n_res >= k && mlp.should_stop(raw, tau)) break;

`predict(raw, out)` applies the same log transforms and normalisation as training. `src/mlp_bench.cpp` checks it
against PyTorch (must agree within 1e-5) and times single calls; results in `results/week4/{ds}_k{k}_inference_timing.json`.

## Results

`results/week4/`: `{ds}_k{k}_test_operating_points.csv` (per policy, graph, target), `_cal_sweep.csv`,
`_gain_error.csv`, `_trace_summary.csv`, `_summary.json`, figures as 300 dpi PNG + PDF. Per-query test outcomes
(`ndis`, `recall`, `ended_by`) in `traces/week4/{ds}/k{k}/test_per_query.csv.gz`.
