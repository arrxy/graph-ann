# DBpedia-OpenAI-1M: learned stopping vs fixed width (weeks 3 to 5)

949,000 OpenAI text-embedding-ada-002 vectors (1,536-d, unit-normalized so squared L2 = 2 - 2 cos), 1,000 held-out
test queries, 40k/5k/5k held-out train/val/cal queries (`tools/prepare_dbpedia_data.py`). Run on Lambda Cloud
(1x A10, 30 vCPU) with `tools/lambda_dbpedia.sh`, 2026-12-13, about 3.5 h (`runs/dbpedia/run_log.json`).
A distance costs 0.67 us here against 0.47 us on GIST1M (same CPU type).

## Matched-recall speedup of the distilled MLP rule over fixed width

`matched_recall.csv` (from `tools/matched_recall.py --ds dbpedia`; report Tables 14-15, Figure 4):

| k | DBpedia (1,536-d) | GIST1M (960-d) | DBpedia work vs fixed width |
|---|---|---|---|
| 1 | 1.19 to 1.72x (median 1.31) | 1.06 to 1.43x (median 1.22) | 0.55 to 0.82 |
| 10 | 1.04 to 1.24x (median 1.07); 0.95: 1.04-1.07, 0.99: 1.08-1.24 | 1.00 to 1.12x (median 1.08) | 0.76 to 0.93 |
| 100 | 1.00 to 1.03x (0.99 target) | 0.90 to 1.03x | 0.89 to 0.90 |

- The k=10 gain grows past GIST1M's at the 0.99 target (HNSW 1.24x, NSG 1.18x) but barely at 0.95.
- k=100 at 0.95 has no same-recall comparison: fixed width cannot go below 0.954 (HNSW) / 0.982-0.984 (Vamana,
  NSG) recall with L >= 100, while the MLP stops at ~0.95 (flagged `extrapolated` in the CSV).
- Fixed width calibrated on cal reached only 0.984-0.990 on test at k=1, 0.99; several MLP settings miss their
  target by 0.001-0.009. Matched recall accounts for both.
