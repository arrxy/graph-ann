"""Matched-recall speedup of the distilled MLP rule (lean observer, wide beam) over fixed width, per k, graph and
target, for one dataset's week-5 run. Same method as report/make_assets.py's GIST1M table: the week-3 fixed-width
test curve (log latency and log ndis vs recall@k, same machine, scaled to the week-5 fixed-width timing at the
calibrated width) is interpolated at the MLP's own test recall.

    python tools/matched_recall.py --ds dbpedia [--results results]
Writes results/week5_{ds}/matched_recall.csv and prints the table plus a per-k range.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--ds', default='dbpedia')
ap.add_argument('--results', default=str(Path(__file__).resolve().parents[1] / 'results'))
a = ap.parse_args()
RES = Path(a.results)
W5 = RES / ('week5' if a.ds == 'sift' else f'week5_{a.ds}')    # SIFT1M: the original run, no suffix
PFX = '' if a.ds == 'sift' else f'{a.ds}_'
GL = pd.read_csv(W5 / 'lean_latency_summary.csv')
GE = pd.read_csv(W5 / 'latency_summary.csv')
out = []
for (k, gr, tgt), d in GL.groupby(['k', 'graph', 'target']):
    fw = d[d.method == 'fixed_width']
    m = d[d.role == 'distilled MLP, lean wide beam']
    if not len(fw) or not len(m):
        continue
    fw, m = fw.iloc[0], m.iloc[0]
    c = pd.read_csv(RES / 'week3' / f'{PFX}fixed_width_{gr}_test.csv').dropna(subset=[f'recall@{k}']).sort_values('L')
    i = int(np.argmin(np.abs(c.ndis.values - fw.ndis_mean)))
    scale = fw.latency_us_mean / (c.latency_ms.iloc[i] * 1e3)
    rc = c[f'recall@{k}'].values
    lat = np.exp(np.interp(m.recall, rc, np.log(c.latency_ms.values * 1e3))) * scale
    nd = np.exp(np.interp(m.recall, rc, np.log(c.ndis.values)))
    b = GE[(GE.k == k) & (GE.graph == gr) & (GE.target == tgt) & (GE.role == 'fastest baseline')]
    out.append(dict(k=k, graph=gr, target=tgt, fw_recall=fw.recall, fw_ms=fw.latency_us_mean / 1e3,
                    mlp_recall=m.recall, mlp_ms=m.latency_us_mean / 1e3, met=m.recall >= tgt - 5e-4,
                    speedup_vs_calibrated=m.speedup_vs_fixed_width, matched_speedup=lat / m.latency_us_mean,
                    matched_work=m.ndis_mean / nd,
                    # MLP recall below the lowest recall fixed width reaches (L >= k): no same-recall point, the
                    # comparison is against fixed width's smallest admissible beam
                    extrapolated=bool(m.recall < rc.min()),
                    best_baseline=b.method.iloc[0] if len(b) else None,
                    baseline_recall=b.recall.iloc[0] if len(b) else np.nan,
                    baseline_speedup=b.speedup_vs_fixed_width.iloc[0] if len(b) else np.nan))
T = pd.DataFrame(out).sort_values(['k', 'target', 'graph'])
T.to_csv(W5 / 'matched_recall.csv', index=False)
pd.set_option('display.width', 200)
print(T.round(3).to_string(index=False))
print('\nmatched-recall speedup range per k:')
for k, d in T.groupby('k'):
    x = d[d.extrapolated]
    if len(x):
        print(f'  (k={k}: {len(x)} row(s) below fixed width\'s lowest recall, left out of the range)')
    d = d[~d.extrapolated]
    print(f'  k={k}: {d.matched_speedup.min():.2f} to {d.matched_speedup.max():.2f}x '
          f'(work {d.matched_work.min():.2f} to {d.matched_work.max():.2f})')
