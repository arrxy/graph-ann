# SIFT1M-trained stopping MLPs on GIST1M, no retraining (k = 100)

Run on the Lambda A10 with `tools/lambda_transfer.sh` (2026-12-13). Models: `mlp_distilled` and `mlp_sup`, pooled
training set, from `ar10067/graph-ann-learned-stopping` (`sift/k100`). GIST1M traces, graphs and fixed-width sweeps are
the ones in `results/week3/gist_*` and `results/week5_gist/` (native GIST1M models).

Three settings:

| setting | weights | feature normalisation | threshold | GIST labels used |
|---|---|---|---|---|
| frozen | SIFT1M | SIFT1M | SIFT1M calibration | none |
| `xsift` (recalibrated) | SIFT1M | SIFT1M | GIST1M cal split | 5k cal queries, threshold only |
| `xsift_renorm` | SIFT1M | GIST1M train traces (unlabelled) | GIST1M cal split | 5k cal queries, threshold only |

## 1. Frozen SIFT1M thresholds do not transfer (`frozen.csv`)

With SIFT1M thresholds, mean recall@100 at the 0.95 target is 0.77 / 0.90 / 0.89 (HNSW / Vamana / NSG, distilled MLP)
and 0.67-0.78 for the supervised MLP: the rule stops far too early. The 0.99 target gives 0.86-0.98. The threshold
is dataset-specific even when the model is not.

## 2. With a recalibrated threshold the SIFT1M model is almost as good as a GIST1M-trained one

Offline replay on GIST1M test queries, distance evaluations at the calibrated setting (all rows meet their target
within 0.002; HNSW cannot reach 0.99 on this graph):

| graph | target | GIST-trained MLP | SIFT-trained MLP (`xsift`) | extra work | patience (no model) |
|---|---|---|---|---|---|
| HNSW | 0.95 | 8,219 | 8,420 | +2.4% | 8,555 |
| Vamana | 0.95 | 6,990 | 7,149 | +2.3% | 7,175 |
| NSG | 0.95 | 6,620 | 6,925 | +4.6% | 6,833 |
| Vamana | 0.99 | 15,723 | 16,051 | +2.1% | 16,515 |
| NSG | 0.99 | 13,511 | 14,556 | +7.7% | 13,960 |

(distilled MLP; the supervised MLP is within 1-3% of these.) The transferred model is 2-8% behind the native one and
level with the tuned patience rule (-3% to +4%).

Live latency (lean observer, wide beam L = 2048, single thread), speedup over fixed width at matched recall
(`live_matched_recall.csv`):

| graph | target | GIST-trained | SIFT-trained (`xsift`) |
|---|---|---|---|
| HNSW | 0.95 | 0.96x | 0.95x |
| Vamana | 0.95 | 0.90x | 0.90x |
| NSG | 0.95 | 0.92x | 0.90x |
| Vamana | 0.99 | 1.03x | 1.02x |
| NSG | 0.99 | 1.03x | 0.99x |

The transferred rule tracks the native one within 4% of live latency.

## 3. Renormalising features on GIST1M makes it worse

`xsift_renorm` (SIFT1M weights, GIST1M feature mean/std) needs 1.7-2.0x the fixed-width work at 0.95 on Vamana and
NSG and is 0.38-0.86x of fixed width live. Standardising each feature separately breaks the relations the network
learned between features (for example between d_k and the work counters), so a per-dataset z-score is not a
substitute for retraining.

## Feature shift (`feature_shift.csv`)

After the log transforms, the two absolute distance features move by about -5.7 SIFT1M standard deviations
(d_k, d_entry: GIST1M distances are much smaller), the work counters by +0.7 to +1.8 (ndis, n_expansions,
evals_since_change: GIST1M queries need about 7x more evaluations), and the ratio and lag features by at most about
1 SD. The MLP is evidently driven mostly by the scale-free features, which is why the recalibrated transfer works.
