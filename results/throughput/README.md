# Learned stopping under multi-threaded and batched search

Run on Lambda Cloud (1x A10 instance, 30 vCPUs of an Intel Xeon Platinum 8358, one thread per core, 200 GB RAM)
with `tools/lambda_throughput.sh`, 2026-12-13/14, 182 min of timing on an otherwise idle box (`run_log.txt`,
`run_record.json`). Tables and the report figure: `python tools/throughput_report.py`.

## Setup

- **Search.** The week-5 C++ search (gtrace traversal, lean observer, C++ MLP), compiled from the week-5 notebook's
  own sources. Queries are spread over T OpenMP threads (dynamic scheduling, one query per grab), with
  T = 1, 4, 8, 16, 30. The work done per query is checked against a pilot run in every timed run, and it is identical,
  so concurrency changes only the timing, never the result.
- **Rules.** The distilled MLP at its week-5 calibrated settings, for targets 0.95 and 0.99: *wide* (lean observer,
  beam 2,048) and *hybrid* (MLP inside the calibrated fixed-width beam L). GIST1M and DBpedia-1M use the GIST/DBpedia
  week-5 models and graphs; SIFT1M uses the week-4 k=100 model with **graphs rebuilt on the box** (the Colab ones
  are on Drive). All test queries are used: 1,000 for GIST1M and DBpedia, 10,000 for SIFT1M.
- **Equal recall.** On each graph, fixed width is timed at the widths that bracket every rule's test recall, at
  the same thread count, in the same interleaved run. Its QPS (and p99) is then interpolated log-linearly at the rule's
  own recall. speedup = rule QPS / fixed-width QPS at equal recall. Rules whose recall is below what fixed width can reach
  (L >= k) have no equal-recall point: SIFT1M at 0.95 (fixed width bottoms out at 0.958 to 0.989), and several
  DBpedia k=100 settings at 0.95.
- **Modes.** *stream*: one parallel loop over the queries (maximum throughput), several shuffled rounds so that each
  measurement takes at least 2 s. *batch*: synchronous batches of B = 30 and B = 240 queries at 30 threads (a batch
  ends when its slowest query does). 3 interleaved repeats, median reported.
- **Bandwidth.** STREAM triad on the box: 15 / 54 / 88 / 127 / 156 GB/s at 1 / 4 / 8 / 16 / 30 threads.

## Results (median over graphs and targets, range in brackets)

QPS speedup over fixed width at equal recall (above 1 means the learned rule is faster). p99 ratio = fixed-width p99
latency / rule p99 latency at equal recall, stream mode at 30 threads (below 1 means the rule's tail is longer).

| dataset | k | rule | stream, 1 thread | stream, 30 threads | batch B=30 | batch B=240 | p99 ratio |
|---|---|---|---|---|---|---|---|
| SIFT1M | 100 | wide | 0.67 (0.63-0.68) | 0.86 (0.82-0.87) | 0.67 | 0.84 | 0.63 |
| SIFT1M | 100 | hybrid | 0.86 (0.84-0.86) | 0.99 (0.98-1.00) | 0.85 | 0.97 | 0.82 |
| GIST1M | 1 | wide | 1.23 (1.06-1.43) | **1.31 (1.14-1.54)** | 0.99 | 1.27 | 0.78 |
| GIST1M | 1 | hybrid | 1.15 (1.06-1.21) | 1.18 (1.08-1.26) | 1.08 | 1.16 | 1.00 |
| GIST1M | 10 | wide | 1.09 (1.00-1.12) | 1.15 (1.08-1.20) | 0.90 | 1.11 | 0.74 |
| GIST1M | 10 | hybrid | 1.11 (1.05-1.15) | 1.14 (1.08-1.22) | 0.94 | 1.11 | 0.73 |
| GIST1M | 100 | wide | 0.97 (0.91-1.04) | 1.05 (1.00-1.12) | 0.95 | 1.04 | 0.83 |
| GIST1M | 100 | hybrid | 0.98 (0.95-1.04) | 1.05 (1.03-1.12) | 0.96 | 1.04 | 0.83 |
| DBpedia-1M | 1 | wide | 1.32 (1.20-1.73) | **1.36 (1.22-1.78)** | 0.91 | 1.27 | 0.65 |
| DBpedia-1M | 1 | hybrid | 1.29 (1.18-2.04) | 1.32 (1.21-2.08) | 1.18 | 1.30 | 1.01 |
| DBpedia-1M | 10 | wide | 1.07 (1.05-1.24) | 1.10 (1.06-1.28) | 0.86 | 1.06 | 0.66 |
| DBpedia-1M | 10 | hybrid | 1.01 (0.87-1.16) | 1.03 (0.88-1.19) | 1.00 | 1.02 | 0.96 |
| DBpedia-1M | 100 | wide | 1.01 (1.01-1.03) | 1.08 (1.08-1.10) | 0.88 | 1.05 | 0.72 |
| DBpedia-1M | 100 | hybrid | 1.06 (1.01-1.12) | 1.10 (1.05-1.16) | 1.00 | 1.08 | 0.93 |

Per graph and target: `equal_recall.csv`. All widths and rules per thread count: `stream.csv`. Raw measurements:
`runs.csv.gz`. Figures: `throughput_speedup.png` (medians), `speedup_vs_threads_{ds}.png` (every setting),
`scaling_fixed_width.png` (parallel efficiency and bandwidth share).

## Findings

1. **The gain survives multi-threading, and grows with it.** In every setting the equal-recall speedup rises
   monotonically from 1 to 30 threads (all 71 settings): by 0.01 to 0.11 on GIST1M and DBpedia, and by 0.13 to 0.19 on
   SIFT1M. SIFT1M k=100 goes from a clear loss (0.67x wide, 0.86x hybrid) to about break-even for the hybrid (0.99x). GIST1M k=100
   goes from 0.97x to 1.05x.
2. **Why: memory bandwidth.** Fixed width parallelises at 42 to 54% efficiency at 30 threads (13x to 16x the
   1-thread QPS). On GIST1M and DBpedia its base-vector reads reach 116 to 129 GB/s, 74 to 82% of the STREAM triad,
   so each distance evaluation costs more as threads are added. The rule's fixed per-checkpoint cost (features,
   MLP call) is compute that does not compete for bandwidth. Its share of the time falls, and the 7 to 35% of
   evaluations it saves are worth more. The learned rules scale better than fixed width (46 vs 43% on GIST1M, 67 vs
   54% on SIFT1M).
3. **Lockstep batches cost the wide-beam rule its gain.** With batches of 30 on 30 threads, each batch waits for its
   slowest query. The wide rule's p99 is 1.1x to 1.9x fixed width's (median 1.4x) at equal recall (it spends its saved work on the
   hard queries), so with B=30 it drops below 1 almost everywhere (0.86x to 0.99x on GIST1M and DBpedia). The hybrid
   bounds the tail with its beam and holds up better (1.08x GIST1M k=1, 1.18x DBpedia k=1). With B=240 the
   stragglers mostly average out: speedups are a median 0.02 below the stream values (at most 0.18).
4. **Practical reading.** For throughput-oriented serving (many concurrent queries, no per-batch barrier), learned
   stopping is at least as good as it was single-threaded. For latency-SLO serving or small synchronous batches, use
   the hybrid (beam-bounded) rule, or recalibrate for a tail target, because the wide rule's tail is longer than fixed
   width's.

## Notes

- **The 30-thread block's long wall time is not oversubscription.** In the log, the 30-thread block takes ~4.5x the
  16-thread block (e.g. DBpedia k=10 NSG 266 s vs 55 s, at load 29.6). The load of ~29 is this run's own 30 OpenMP
  threads, on 30 vCPUs with one thread per core, and nothing else ran. The 30-thread block runs three modes
  (stream, B=30, B=240) where the others run one, so 3x the measurements. Each measurement also overshoots its 2 s
  target (2.2 to 2.6 s vs 1.6 s at 16 threads), because the round count is sized from a pilot estimate and per-query
  time grows with bandwidth contention. Per mode the cost is in line with the other thread counts, and the
  stream-mode QPS keeps rising up to 30 threads.
- SIFT1M graphs were rebuilt (HNSW 49 s, Vamana 26 s, NSG 79 s on 30 threads), so the SIFT1M rules land near, not on,
  their Colab calibration (hybrid 0.95: 0.923 to 0.938 recall, as on Colab). Equal recall is measured on the same
  graph, so the comparison is unaffected.
- DBpedia HNSW k=1 at 0.99: the hybrid's 2.0x comes from fixed width's plateau (0.993 at L=512, 0.996 at L=768 to
  1,024). A few queries need very wide beams there, and the rule reaches 0.995 with 41% of the work.
- Equal-recall interpolation is between measured widths 1.5x apart. Within that bracket it is an estimate, not a
  measurement.
