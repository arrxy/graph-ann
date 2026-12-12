# Week 2: Li et al. (SIGMOD 2020) learned early termination, GIST1M HNSW

Produced by [`week2_li_replication.ipynb`](../../week2_li_replication.ipynb) on a Colab CPU High-RAM runtime (8 cores, AMD EPYC 7B12), with the authors' Faiss 1.5.2 fork. The run used the **authors' own populated GIST1M HNSW16 index** (M=16, efConstruction=500), downloaded from their link. Its stored vectors match our base vectors exactly, so this is a strict artifact rerun on their exact graph.

## Headline

On the official 1,000 queries, learned early stopping cuts mean single-query latency by **23% at recall@1 0.95 and 33% at 0.99**. The paper reports 18% and 43%. The fixed-efSearch settings that reach each target are **identical** to the authors' `run.sh` (163, 199, 260, 372, 687, 11853). The released model's tuned multipliers are also identical (478, 548, 630, 772, 1282, 14899).

| recall@1 target | fixed efSearch | fixed ms | learned ms (ours) | reduction (ours) | released model | paper |
|---|---|---|---|---|---|---|
| 0.95 | 163 | 3.44 | 2.63 | 23% (19 to 31) | 19% | 18% |
| 0.96 | 199 | 4.04 | 3.30 | 18% (12 to 26) | 22% | 22% |
| 0.97 | 260 | 4.96 | 3.52 | 29% (27 to 31) | 31% | 30% |
| 0.98 | 372 | 6.70 | 4.28 | 36% (34 to 37) | 37% | 39% |
| 0.99 | 687 | 11.22 | 7.48 | 33% (29 to 36) | 37% | 43% |
| 0.999 | 11853 | 222.8 | 85.7 | 62% (61 to 62) | 63% | 83% |

In brackets: the range of the per-repeat reduction across 5 interleaved timing repeats (2 at 0.999). "Released model" is the authors' `GIST1M_HNSW16_model_thresh1260_Log_Full.txt` with their `pred_max`. The other learned column is our retrained model. Absolute times are not comparable with the paper's hardware. Latency on shared Colab VMs is noisy, so compare the methods within a run (they were timed interleaved in shuffled order), not across sessions.

**Held-out protocol.** Here the model is trained without our validation and calibration rows, and efSearch and the multiplier are tuned on the 5,000 calibration queries, then run once on the test queries. Both methods still hit their targets on test (0.959 and 0.958 at 0.95; 0.994 and 0.994 at 0.99). Latency falls 19% at 0.95 and 25% at 0.99. Tuning on test, as the artifact does, flatters both methods. It does not change the conclusion.

## Paper items

- **Figure 5:** `gist_hnsw_discovery_cdf.{png,pdf}`, with `gist_hnsw_discovery_stats_li2020.csv`. The median query finds its true neighbour after 404 base-layer distance evaluations. The 80th percentile needs 1,280 and the 99th needs 11,878. Learn vectors have the same distribution. 1 of 1,000 test queries and 781 of 500,000 learn vectors never find it (the paper's graph-connectivity cases).
- **Prediction threshold:** 1,301 evaluations, the 80th percentile on the first 10,000 learn vectors (the paper used 1,260). The other quantiles are 399, 572, 831 and 2,568 against the paper's 381, 554, 801 and 2,441.
- **Table 7:** in `gist_hnsw_lgbm_error_li2020.csv`. With all features: MAE 946, MAPE 123%, RMSE 4,826 (paper: 943, 121%, 4,828). Query only: 1,010, 150%, 4,883 (paper: 1,011, 155%, 4,877).
- **Table 6:** in `gist_hnsw_lgbm_importance_li2020.csv`. Importance is 28.2% for the query, 1.3% for d_start, 29.3% for d_1st, 0.6% for d_10th, 18.0% for 1st/start and 22.6% for 10th/start (paper: 27.65, 1.26, 29.38, 0.74, 18.80, 22.17).
- **Figure 9:** `gist_hnsw_recall_vs_ndis.{png,pdf}` and `gist_hnsw_recall_vs_ndis_li2020.csv`, measured live in the fork rather than simulated. At matched recall the full-feature model needs 21% fewer distance evaluations at 0.95, 30% fewer at 0.99 and 8% fewer at 0.999 (`gist_hnsw_latency_table_li2020.csv`). The query-only model and a fixed distance budget sit between the two.
- **Table 9 and Figure 11:** `gist_hnsw_latency_table_li2020.csv`, `gist_hnsw_latency_runs_li2020.csv` and `gist_hnsw_latency_vs_recall.{png,pdf}`.

## Notes for the report

- At 0.999 the learned search saves 62% of the time but only 8% of the distance evaluations. Native Faiss search at efSearch about 12,000 pays a lot per evaluation, because its bounded candidate queue does linear-time pops. The learned mode uses an unbounded heap. So some of the high-recall speedup comes from the queue implementation, not from stopping earlier.
- Our reductions are smaller than the paper's at 0.99 (33% vs 43%) and 0.999 (62% vs 83%). They match closely from 0.95 to 0.98. Our fixed-efSearch latencies relative to the learned ones are lower than theirs, which is consistent with different CPUs and memory systems.
- Every search uses k = 100 and reads recall@1 from the first result, as the authors' benchmark does. Recall is tie-aware. Our ground truth matches the authors' on all test queries and on 99.996% of the 50,000 learn rows we computed.
- Distance evaluations count the base layer only, and the upper-layer descent is identical for every policy. The fork was patched only to report those counts for its custom search modes.
- Ground-truth agreement, graph checks, thresholds and the run environment are in `gist_gt_agreement_with_li2020.json`, `gist_hnsw_graph_li2020.json` and `run_record_li2020.json`. The raw worker outputs (sweep, operating-point searches, latency repeats) are in `raw/`.
- The annotation in the discovery CDF overlaps the legend in this rendering. The plotting cell is fixed and will redraw it cleanly the next time it runs.
