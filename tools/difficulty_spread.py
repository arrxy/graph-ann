"""Per-query difficulty spread by dataset: how unevenly the test queries need work, and whether the learned
stopping gain grows with that spread (the query-distribution-mismatch hypothesis).

A query's difficulty is its oracle stopping work: the base-layer distance evaluations a best-first search (beam
2,048, same traversal for every graph) needs before it has found the target share of its exact top-k (0.95 at
k = 100, 0.9 at k = 10, all of it at k = 1; week 3's definition). Spread is scale-free: p90/p10, p95/p50 and p99/p50 of
that work, so a 200-d dataset and a 960-d one compare directly. Queries that never reach the target within the
trace's work cap count at the cap, which makes the traces' spread a lower bound when `reached` is well below 1.

Two sources, best first:
  traces   ROOT/traces/week3/{ds}/{graph}/k{k}/test.npz (exact, from the per-neighbour discovery counts `disc`)
  summary  results/week3/{ds_}trace_summary.csv under --results, else this repository's results/ (median and p95
           at checkpoint granularity, so only p95/p50 there)
and, where present, the matched-recall MLP speedup from results/week5[_ds]/matched_recall.csv
(tools/matched_recall.py).

    python tools/difficulty_spread.py --root ~/ann_project [--results results] [--ds sift,gist,dbpedia,t2i]
Writes results/difficulty_spread/{spread.csv, spread_vs_speedup.csv, oracle_work_cdf.png/.pdf}.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=str(Path('~/ann_project').expanduser()), help='ann_project root (for traces)')
ap.add_argument('--results', default=str(Path(__file__).resolve().parents[1] / 'results'))
ap.add_argument('--ds', default='sift,gist,dbpedia,t2i')
ap.add_argument('--summary-only', action='store_true', help='ignore traces: same source for every dataset')
ap.add_argument('--out', default=None, help='output folder (default RESULTS/difficulty_spread)')
a = ap.parse_args()
RES, ROOT = Path(a.results), Path(a.root)
REPO_RES = Path(__file__).resolve().parents[1] / 'results'      # committed SIFT1M / GIST1M tables as a fallback
def find(rel):
    for base in [RES, REPO_RES]:
        if (base / rel).exists():
            return base / rel
    return None
OUT = Path(a.out) if a.out else RES / 'difficulty_spread'
OUT.mkdir(parents=True, exist_ok=True)
LABEL = {'sift': 'SIFT1M', 'gist': 'GIST1M', 'dbpedia': 'DBpedia-OpenAI-1M', 't2i': 'Yandex T2I-1M (text -> image)'}
TARGET = {1: 1.0, 10: 0.9, 100: 0.95}      # week 3's oracle targets (trace_summary.csv)
GRAPHS, KS = ['hnsw', 'vamana', 'nsg'], [1, 10, 100]


def oracle_work(path, k):
    """Per test query: evaluations until ceil(target * k) exact neighbours were found (inf if never)."""
    z = np.load(path)
    disc = z['disc'].astype(np.float64)
    disc[disc < 0] = np.inf
    need = int(np.ceil(TARGET[k] * k - 1e-9))
    return np.sort(disc, axis=1)[:, need - 1]


rows, curves = [], {}
for ds in a.ds.split(','):
    pfx = '' if ds == 'sift' else f'{ds}_'
    summ = find(f'week3/{pfx}trace_summary.csv')
    S = pd.read_csv(summ) if summ else None
    for g in GRAPHS:
        for k in KS:
            r = dict(ds=ds, dataset=LABEL.get(ds, ds), graph=g, k=k, target=TARGET[k])
            tp = ROOT / 'traces' / 'week3' / ds / g / f'k{k}' / 'test.npz'
            if tp.exists() and not a.summary_only:
                w = oracle_work(tp, k); ok = np.isfinite(w)
                cap = json.load(open(tp.with_suffix('.json'))).get('cap', np.nan) if tp.with_suffix('.json').exists() else np.nan
                # queries that never reach the target count at the work cap (a lower bound), so a dataset with
                # many such queries shows a lower spread than it has, never a higher one
                wf = np.where(ok, w, cap if np.isfinite(cap) else np.nanmax(w[ok]))
                q = {p: float(np.percentile(wf, p)) for p in [10, 25, 50, 75, 90, 95, 99]}
                r.update(source='traces', queries=len(w), reached=float(ok.mean()),
                         **{f'p{p}': v for p, v in q.items()}, mean=float(wf.mean()),
                         cv=float(wf.std() / wf.mean()), p90_p10=q[90] / q[10], p95_p50=q[95] / q[50],
                         p99_p50=q[99] / q[50])
                curves[(ds, g, k)] = (w, q[50])
            elif S is not None:
                s = S[(S.graph == g) & (S.k == k) & (S.split == 'test')]
                if not len(s):
                    continue
                s = s.iloc[0]
                r.update(source='summary', queries=int(s.queries), reached=float(s.oracle_reached),
                         p50=float(s.oracle_median_ndis), p95=float(s.oracle_p95_ndis),
                         p95_p50=float(s.oracle_p95_ndis / s.oracle_median_ndis))
            else:
                continue
            rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(OUT / 'spread.csv', index=False)
pd.set_option('display.width', 220)
cols = [c for c in ['dataset', 'graph', 'k', 'source', 'reached', 'p10', 'p50', 'p90', 'p95', 'p90_p10', 'p95_p50',
                    'p99_p50', 'cv'] if c in T]
print(T[cols].round(3).to_string(index=False))

# spread next to the matched-recall speedup of the distilled MLP (lean observer), per dataset and k
sp = []
for ds in T.ds.unique():
    f = find(('week5' if ds == 'sift' else f'week5_{ds}') + '/matched_recall.csv')
    if f is None:
        continue
    M = pd.read_csv(f)
    for k, d in M.groupby('k'):
        t = T[(T.ds == ds) & (T.k == k)]
        sp.append(dict(dataset=LABEL.get(ds, ds), k=k, p95_p50_median=float(t.p95_p50.median()),
                       reached_min=float(t.reached.min()),
                       speedup_min=float(d.matched_speedup.min()), speedup_median=float(d.matched_speedup.median()),
                       speedup_max=float(d.matched_speedup.max()), work_ratio_median=float(d.matched_work.median())))
if sp:
    P = pd.DataFrame(sp).sort_values(['k', 'p95_p50_median'])
    P.to_csv(OUT / 'spread_vs_speedup.csv', index=False)
    print('\nspread (p95/p50 of oracle work, median over graphs) vs matched-recall MLP speedup:')
    print(P.round(3).to_string(index=False))

# CDF of oracle work relative to each run's median (log x), where per-query traces exist
if curves:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    COL = {'sift': '#4e79a7', 'gist': '#f28e2b', 'dbpedia': '#59a14f', 't2i': '#e15759'}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, k in zip(axs, KS):
        for (ds, g, kk), (w, med) in curves.items():
            if kk != k: continue
            x = np.sort(w / med); y = np.arange(1, len(x) + 1) / len(x)
            ax.step(x[np.isfinite(x)], y[np.isfinite(x)], where='post', color=COL.get(ds, 'k'), lw=1.4,
                    ls={'hnsw': '-', 'vamana': '--', 'nsg': ':'}[g],
                    label=f'{LABEL.get(ds, ds).split(" ")[0]} {g}')
        ax.set_xscale('log'); ax.axvline(1, color='0.8', lw=0.8)
        ax.set_title(f'k = {k}: work to recall {TARGET[k]} / median'); ax.set_xlabel('oracle work / median (test)')
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('share of test queries'); axs[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'oracle_work_cdf.{ext}', dpi=300)
print('wrote', OUT)
