# Per-query difficulty spread across datasets

Made by `tools/difficulty_spread.py`. A query's difficulty is its oracle work: the base-layer distance evaluations it
needs before it has found the target share of its exact top-k (all of it at k=1, 90% at k=10, 95% at k=100).

- `spread.csv`, `spread_vs_speedup.csv`: `--summary-only`, from each run's week-3 `trace_summary.csv` (checkpoint
  level, median and p95 only). Same source for SIFT1M, GIST1M, DBpedia and T2I; the report's Table "spread" uses these.
- `spread_traces.csv`, `spread_vs_speedup_traces.csv`, `oracle_work_cdf.{png,pdf}`: exact per-query quantiles from
  the traces on the Lambda VM (GIST1M, DBpedia, T2I; SIFT1M falls back to its summary). Made before the k=10 target
  was aligned with week 3, so their k=10 rows require all ten neighbours (stricter than 90%).
