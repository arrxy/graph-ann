# GIST1M: learned stopping vs fixed width (weeks 3 to 5 on GIST1M)

Run on Lambda Cloud (1x A10, 30 vCPU) with `tools/lambda_gist.sh`, 2026-12-13, about 5 h end to end
(`runs/gist/run_log.json`; executed notebooks in `runs/gist/`). 1,000 official test queries, thresholds and beam
widths calibrated on 5,000 held-out learn queries, 5 interleaved single-thread repeats.

## Live latency: distilled MLP rule (lean observer, wide beam) vs fixed-width beam

Speedup = fixed-width mean latency / MLP mean latency at the setting each was calibrated to for the target.
"Best non-learned" is the fastest of fixed budget and patience (section E). "(miss)" = test recall below the target
(most by under 0.001; NSG k=1 at 0.99 by 0.005).

| k | graph | target | fixed-width recall | fixed-width ms | MLP recall | MLP work vs fixed | MLP speedup | best non-learned (recall / speedup) |
|---|---|---|---|---|---|---|---|---|
| 1 | hnsw | 0.95 | 0.959 | 2.03 | 0.947 (miss) | 0.62 | **1.48x** | - |
| 1 | hnsw | 0.99 | 0.993 | 6.53 | 0.991 | 0.60 | **1.57x** | patience 0.988 / 1.08x |
| 1 | nsg | 0.95 | 0.960 | 1.55 | 0.948 (miss) | 0.68 | **1.35x** | patience 0.936 / 0.99x |
| 1 | nsg | 0.99 | 0.990 | 3.48 | 0.985 (miss) | 0.66 | **1.38x** | - |
| 1 | vamana | 0.95 | 0.966 | 1.72 | 0.957 | 0.63 | **1.45x** | patience 0.960 / 0.97x |
| 1 | vamana | 0.99 | 0.991 | 3.85 | 0.991 | 0.64 | **1.43x** | - |
| 10 | hnsw | 0.95 | 0.965 | 2.90 | 0.949 (miss) | 0.67 | **1.35x** | fixed_budget 0.949 / 1.05x |
| 10 | hnsw | 0.99 | 0.994 | 9.17 | 0.991 | 0.68 | **1.41x** | fixed_budget 0.991 / 1.07x |
| 10 | nsg | 0.95 | 0.960 | 1.89 | 0.951 | 0.80 | **1.12x** | patience 0.947 / 1.02x |
| 10 | nsg | 0.99 | 0.992 | 4.66 | 0.990 (miss) | 0.71 | **1.28x** | patience 0.989 / 1.10x |
| 10 | vamana | 0.95 | 0.963 | 2.15 | 0.950 | 0.74 | **1.21x** | patience 0.950 / 1.09x |
| 10 | vamana | 0.99 | 0.993 | 5.25 | 0.991 | 0.73 | **1.26x** | patience 0.992 / 1.04x |
| 100 | hnsw | 0.95 | 0.966 | 5.20 | 0.949 (miss) | 0.70 | **1.29x** | patience 0.950 / 1.18x |
| 100 | nsg | 0.95 | 0.962 | 3.38 | 0.950 (miss) | 0.82 | **1.06x** | patience 0.950 / 0.98x |
| 100 | nsg | 0.99 | 0.994 | 8.17 | 0.989 (miss) | 0.71 | **1.28x** | fixed_budget 0.989 / 1.06x |
| 100 | vamana | 0.95 | 0.966 | 3.81 | 0.950 (miss) | 0.77 | **1.14x** | patience 0.949 / 1.05x |
| 100 | vamana | 0.99 | 0.994 | 9.12 | 0.990 | 0.74 | **1.24x** | patience 0.990 / 1.13x |

Sources: `lean_latency_summary.csv`, `latency_summary.csv`, `operating_points.csv`.

## Matched recall (the number to quote)

Fixed width overshoots its targets, so the table above overstates the gain. Interpolating the week-3 fixed-width test
curve (log latency vs recall, same VM, scaled to the live fixed-width timing) at the MLP's own recall gives the
**matched-recall speedup** (\`report/make_assets.py\`, report Table 11):

| k | matched-recall speedup (3 graphs x 2 targets) | work vs fixed width at matched recall |
|---|---|---|
| 1 | 1.06 to 1.43x (HNSW 0.99: 1.33x, Vamana 0.99: 1.43x) | 0.64 to 0.85 |
| 10 | 1.00 to 1.12x | 0.81 to 0.89 |
| 100 | 0.90 to 1.03x (break-even) | 0.87 to 0.96 |

## Notes

- **Fixed width overshoots.** Its calibrated widths land at 0.959 to 0.966 recall at the 0.95 target and 0.990 to 0.994
  at 0.99. Near saturation even 0.002 of recall is worth a lot of work, so use the matched-recall numbers above.
- **Speedup grows as k shrinks**: at matched recall 1.06 to 1.43x at k=1, 1.00 to 1.12x at k=10, 0.90 to 1.03x at k=100.
  On SIFT1M top-100 the same rule ran at 0.70 to 1.06x of the calibrated fixed width.
- **Learned beats non-learned stopping by much more at small k.** At k=100 patience is close (1.13 to 1.18x where it meets the
  target; the pre-registered k=100/0.95 test gives the MLP only 1.01 to 1.03x over it). At k=1 and 10 the non-learned
  rules give at most 1.10x.
- **No beam-width features (`results/week5_gist_nobeam/`).** Dropping frontier size and frontier-minimum ratio fixes the
  hybrid rule: inside a narrow beam it now meets 0.95 on all three graphs at k=100 (1.30x HNSW, 1.12x NSG, 1.20x Vamana),
  where the full-feature hybrid missed on HNSW. Work and wide-beam latency are unchanged (within 1 to 2%).
  The formal test against fixed width still fails recall non-inferiority, but only because fixed width sits at 0.966.
- **Graphs.** HNSW was rebuilt with current Faiss (M=16, efConstruction=500); Li et al.'s index was not used. Its
  base layer reaches 97.9% of nodes from the entry, and fixed width tops out at recall@100 0.989 at L=2,048, so HNSW
  has no k=100 / 0.99 operating point. NSG used the README GIST1M settings with a kNN graph built here.
