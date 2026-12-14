"""Tables and the report figure for the multi-threaded / batched search run (results/throughput/, written by
tools/thread_scaling.py). Run from the repository root:

    python tools/throughput_report.py

Writes results/throughput/summary.csv (per dataset, k, rule, mode: min / median / max equal-recall speedup and the
median p99 ratio), report/tables/throughput.tex and report/figures/throughput_speedup.pdf.
"""
import os
import numpy as np
import pandas as pd

R = 'results/throughput'
DS = {'sift': 'SIFT1M', 'gist': 'GIST1M', 'dbpedia': 'DBpedia-1M'}
RULE = {'mlp_wide': 'wide', 'mlp_hybrid': 'hybrid'}

E = pd.read_csv(f'{R}/equal_recall.csv').dropna(subset=['speedup_equal_recall'])
E['measure'] = np.where(E['mode'] == 'stream', E.speedup_equal_recall, E.batch_speedup_equal_recall)
E['setting'] = np.where(E['mode'] == 'stream', 'stream T=' + E.threads.astype(str), 'batch B=' + E.batch.astype(str))
S = (E.groupby(['ds', 'k', 'rule', 'setting'])
     .agg(n=('measure', 'size'), speedup_min=('measure', 'min'), speedup_median=('measure', 'median'),
          speedup_max=('measure', 'max'), p99_ratio_median=('p99_ratio_fw_over_rule', 'median'),
          work_median=('work_vs_fw_equal_recall', 'median'))
     .reset_index())
S.to_csv(f'{R}/summary.csv', index=False)


def cell(d, setting):
    x = d[d.setting == setting]
    if x.empty:
        return '--'
    x = x.iloc[0]
    return f'{x.speedup_median:.2f} ({x.speedup_min:.2f}--{x.speedup_max:.2f})'


rows = []
for ds in ['sift', 'gist', 'dbpedia']:
    for k in sorted(S[S.ds == ds].k.unique()):
        for rule in ['mlp_wide', 'mlp_hybrid']:
            d = S[(S.ds == ds) & (S.k == k) & (S.rule == rule)]
            if d.empty:
                continue
            p99 = d[d.setting == 'stream T=30'].p99_ratio_median
            rows.append(f'{DS[ds]} & {k} & {RULE[rule]} & {int(d.n.max())} & {cell(d, "stream T=1")} & {cell(d, "stream T=30")} & '
                        f'{cell(d, "batch B=30")} & {cell(d, "batch B=240")} & {p99.iloc[0]:.2f} \\\\')
        rows.append('\\addlinespace')
os.makedirs('report/tables', exist_ok=True)
open('report/tables/throughput.tex', 'w').write('\n'.join(rows[:-1]) + '\n')

# Figure: median equal-recall speedup vs threads (stream), one line per (dataset, k, rule)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
st = E[E['mode'] == 'stream'].groupby(['ds', 'k', 'rule', 'threads']).speedup_equal_recall.median().reset_index()
COL = {1: '#0a3069', 10: '#2f6fb3', 100: '#8fb8e0'}
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=150, sharey=True)
for ax, ds in zip(axes, ['sift', 'gist', 'dbpedia']):
    for (k, rule), e in st[st.ds == ds].groupby(['k', 'rule']):
        ax.plot(e.threads, e.speedup_equal_recall, color=COL[k], ls='-' if rule == 'mlp_wide' else '--',
                marker='o' if rule == 'mlp_wide' else 's', ms=3, lw=1.4, label=f'k={k}, {RULE[rule]}')
    ax.axhline(1, color='#59636e', lw=0.8, zorder=0)
    ax.set_xscale('log', base=2); ax.set_xticks([1, 4, 8, 16, 30]); ax.set_xticklabels([1, 4, 8, 16, 30])
    ax.grid(color='#e6e8eb', lw=0.6); ax.set_title(DS[ds], fontsize=10); ax.set_xlabel('threads')
    ax.legend(fontsize=6.5, frameon=False)
axes[0].set_ylabel('QPS speedup over fixed width\nat equal recall (median)')
fig.tight_layout()
os.makedirs('report/figures', exist_ok=True)
fig.savefig('report/figures/throughput_speedup.pdf', bbox_inches='tight')
fig.savefig(f'{R}/throughput_speedup.png', bbox_inches='tight')
print(S[S.setting.isin(['stream T=1', 'stream T=30', 'batch B=30', 'batch B=240'])].round(3).to_string(index=False))
