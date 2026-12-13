"""Build the report's LaTeX tables and summary figure from results/.

Run from the repository root:  python report/make_assets.py
Writes report/tables/*.tex and report/figures/*.pdf. Every number in the
tables comes from the CSV/JSON files under results/, so rerunning this after
a results update keeps the report in sync.
"""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAB = ROOT / "report" / "tables"
FIG = ROOT / "report" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

GRAPHS = ["hnsw", "vamana", "nsg"]
GNAME = {"hnsw": "HNSW", "vamana": "Vamana", "nsg": "NSG"}
MNAME = {
    "fixed_width": "Fixed width (beam $L$)",
    "fixed_budget": "Fixed distance budget",
    "patience": "Patience",
    "li_budget": "Li et al.\\ budget, top-1 label",
    "lgbm_retarget": "LightGBM budget, 95\\% overlap label",
    "darth_recall": "Current recall (DARTH-style)",
    "lgbm_gain": "LightGBM future gain",
    "teacher": "Transformer teacher",
    "mlp_sup": "MLP, supervised",
    "mlp_distilled": "MLP, distilled",
    "oracle": "Oracle (per query)",
}
ORDER = ["fixed_width", "fixed_budget", "patience", "li_budget", "lgbm_retarget",
         "darth_recall", "lgbm_gain", "teacher", "mlp_sup", "mlp_distilled"]


def write(name, text):
    (TAB / name).write_text(text)
    print("wrote", TAB / name)


def pct(x):
    return f"{x:.0f}\\%"


# ---------------------------------------------------------------- week 2
w2 = pd.read_csv(RES / "week2" / "gist_hnsw_latency_table_li2020.csv")
rows = []
for _, r in w2.iterrows():
    proto = {"full": "rerun", "released": "released", "heldout_full": "held-out"}[r.learned]
    rows.append(
        f"{proto} & {r.target:g} & {int(r.fixed_efSearch)} & {r.fixed_latency_ms:.2f} & "
        f"{r.learned_latency_ms:.2f} & {r['latency_reduction_%']:.0f}\\% "
        f"({r['latency_reduction_min_%']:.0f}--{r['latency_reduction_max_%']:.0f}) & "
        f"{r['ndis_reduction_%']:.0f}\\% & {r['paper_reduction_%']:.0f}\\% \\\\"
    )
    if r.target == 0.999:
        rows.append("\\midrule")
write("week2_latency.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- week 3 graphs
g = pd.read_csv(RES / "week3" / "graphs.csv")
fw = {gr: pd.read_csv(RES / "week3" / f"fixed_width_{gr}_test.csv") for gr in GRAPHS}
rows = []
for _, r in g.iterrows():
    p = json.loads(r.params)
    if r.graph == "nsg":  # the kNN-graph (NN-Descent) parameters make the row too long
        p = {k: p[k] for k in ("L", "R", "C")} | {"kNN K": p["K"]}
    ps = ", ".join(f"{k}={v}" for k, v in p.items())
    t = fw[r.graph]
    def at(L, col):
        return t.loc[t.L == L, col].iloc[0]
    rows.append(
        f"{GNAME[r.graph]} & \\footnotesize {ps} & {r.avg_out_degree:.1f} & {r.build_minutes:.1f} & "
        f"{at(128, 'recall@100'):.3f} / {at(128, 'ndis'):,.0f} & {at(256, 'recall@100'):.3f} / {at(256, 'ndis'):,.0f} \\\\"
    )
write("graphs.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- week 4 gain error
ge = pd.read_csv(RES / "week4" / "sift_k100_gain_error.csv")
ge = ge[(ge.train_set == "pooled") & (ge.split == "test")]
rows = []
for m in ["teacher", "mlp_distilled", "mlp_sup", "lgbm_gain"]:
    cells = []
    for H in [128, 512]:
        for gr in GRAPHS:
            v = ge[(ge.model == m) & (ge.graph == gr) & (ge.H == H)].mae.iloc[0]
            cells.append(f"{1000 * v:.2f}")
    rows.append(f"{MNAME[m]} & " + " & ".join(cells) + " \\\\")
write("gain_error.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- week 5 operating points
op = pd.read_csv(RES / "week5" / "operating_points.csv")
op = op[(op.k == 100) & op.train.isin(["-", "pooled"])]
og = pd.read_csv(RES / "week5" / "oracle_gap.csv")
og = og[(og.k == 100) & og.train.isin(["-", "pooled"])]
orc = og[og.method == "oracle"].set_index(["target", "graph"]).ndis

rows = []
for m in ORDER + ["oracle"]:
    cells = []
    for tgt in [0.95, 0.99]:
        for gr in GRAPHS:
            if m == "oracle":
                r = og[(og.method == "oracle") & (og.graph == gr) & (og.target == tgt)].iloc[0]
                ratio = r.ndis / op[(op.method == "fixed_width") & (op.graph == gr) & (op.target == tgt)].ndis.iloc[0]
            else:
                r = op[(op.method == m) & (op.graph == gr) & (op.target == tgt)].iloc[0]
                ratio = r.ndis_vs_fixed_width
            cells.append(f"{ratio:.2f} \\tiny({r.recall:.3f})")
    if m == "oracle":
        rows.append("\\midrule")
    rows.append(f"{MNAME[m]} & " + " & ".join(cells) + " \\\\")
    if m == "fixed_width":
        rows.append("\\midrule")
write("operating_points.tex", "\n".join(rows) + "\n")

# fixed-width absolute row for the caption-free reference
rows = []
for tgt in [0.95, 0.99]:
    cells = []
    for gr in GRAPHS:
        r = op[(op.method == "fixed_width") & (op.graph == gr) & (op.target == tgt)].iloc[0]
        cells.append(f"$L={int(r.theta)}$, {r.ndis:,.0f}")
    rows.append(f"{tgt:g} & " + " & ".join(cells) + " \\\\")
write("fixed_width_ref.tex", "\n".join(rows) + "\n")

# ratio to oracle
rows = []
for m in ["fixed_width", "fixed_budget", "patience", "li_budget", "lgbm_retarget", "darth_recall",
          "lgbm_gain", "teacher", "mlp_sup", "mlp_distilled"]:
    cells = []
    for tgt in [0.95, 0.99]:
        for gr in GRAPHS:
            r = og[(og.method == m) & (og.graph == gr) & (og.target == tgt)].iloc[0]
            cells.append(f"{r.ndis / orc[(tgt, gr)]:.2f}")
    rows.append(f"{MNAME[m]} & " + " & ".join(cells) + " \\\\")
write("oracle_ratio.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- transfer
tr = pd.read_csv(RES / "week5" / "transfer.csv")
rows = []
for m in ["li_budget", "darth_recall", "lgbm_gain", "mlp_distilled"]:
    for s in ["transfer, frozen", "transfer, recalibrated"]:
        cells = []
        for tgt in [0.95, 0.99]:
            for gr in GRAPHS:
                r = tr[(tr.model == m) & (tr.setting == s) & (tr.target_graph == gr) & (tr.target == tgt)].iloc[0]
                c = f"{r.recall:.3f}/{r.ndis_vs_in_domain:.2f}"
                if r.recall < tgt - 0.002:
                    c = "\\textbf{" + c + "}"
                cells.append(c)
        lab = MNAME[m] if s.endswith("frozen") else ""
        rows.append(f"{lab} & {s.split(', ')[1]} & " + " & ".join(cells) + " \\\\")
    rows.append("\\midrule")
write("transfer.tex", "\n".join(rows[:-1]) + "\n")

# ---------------------------------------------------------------- live latency
ls = pd.read_csv(RES / "week5" / "latency_summary.csv")
ll = pd.read_csv(RES / "week5" / "lean_latency_summary.csv")
rows = []
for tgt in [0.95, 0.99]:
    for gr in GRAPHS:
        a = ls[(ls.graph == gr) & (ls.target == tgt)]
        b = ll[(ll.graph == gr) & (ll.target == tgt)]
        fwa = a[a.method == "fixed_width"].iloc[0]
        tra = a[a.name.str.startswith("mlp_distilled")].iloc[0]
        fwb = b[b.method == "fixed_width"].iloc[0]
        lean = b[b.name.str.contains("mlp_distilled") & b.name.str.contains("lean wide")].iloc[0]
        hyb = b[b.name.str.contains("mlp_distilled") & b.name.str.contains("hybrid")].iloc[0]
        rows.append(
            f"{tgt:g} & {GNAME[gr]} & {fwa.recall:.3f} & {fwa.latency_us_mean:.0f} & "
            f"{tra.latency_us_mean:.0f} ({tra.speedup_vs_fixed_width:.2f}$\\times$) & "
            f"{fwb.latency_us_mean:.0f} & {lean.latency_us_mean:.0f} ({lean.speedup_vs_fixed_width:.2f}$\\times$) & "
            f"{int(hyb.L)} & {hyb.recall:.3f} & {hyb.latency_us_mean:.0f} ({hyb.speedup_vs_fixed_width:.2f}$\\times$) \\\\"
        )
    if tgt == 0.95:
        rows.append("\\midrule")
write("latency.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- figure: k=100 frontier
fr = pd.read_csv(RES / "week5" / "frontier_test.csv")
fr = fr[(fr.k == 100) & fr.train.isin(["-", "pooled"])]
style = {
    "fixed_width": ("#1f4e9c", "-"),
    "fixed_budget": ("#8a8f98", "--"),
    "patience": ("#b8bcc2", ":"),
    "li_budget": ("#d1801f", "-"),
    "darth_recall": ("#7a3fc4", "-"),
    "lgbm_gain": ("#2a8a3e", "-"),
    "mlp_distilled": ("#c4213a", "-"),
}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
for ax, gr in zip(axes, GRAPHS):
    for m, (c, ls_) in style.items():
        d = fr[(fr.graph == gr) & (fr.method == m)].sort_values("ndis")
        ax.plot(d.ndis, d.recall, color=c, ls=ls_, lw=1.3, label=MNAME[m].replace("\\", "").replace("$L$", "L"))
        p = op[(op.graph == gr) & (op.method == m)]
        ax.scatter(p.ndis, p.recall, color=c, s=12, zorder=3, edgecolor="white", linewidth=0.5)
    o = og[(og.graph == gr) & (og.method == "oracle")]
    ax.scatter(o.ndis, o.recall, marker="*", color="black", s=40, zorder=4, label="Oracle (per query)")
    ax.set_xscale("log")
    ax.set_xlim(1500, 9000)
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2000, 3000, 4000, 6000, 8000]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0.90, 1.0)
    ax.set_title(f"{GNAME[gr]}, k = 100", fontsize=9)
    ax.set_xlabel("mean distance evaluations (test)")
    ax.grid(alpha=0.3, lw=0.5)
    for y in (0.95, 0.99):
        ax.axhline(y, color="0.6", lw=0.5, ls="--")
axes[0].set_ylabel("mean recall@100")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(FIG / "frontier_k100.pdf", bbox_inches="tight")
print("wrote", FIG / "frontier_k100.pdf")

# ---------------------------------------------------------------- matched-recall comparison at 0.99
# Fixed width overshoots its target because L moves in coarse steps (and L >= k = 100).
# Interpolate the fixed-width test curve (log ndis vs recall) at each rule's own test recall.
import numpy as np  # noqa: E402

rows = []
matched = {}
for m in ["darth_recall", "lgbm_retarget", "lgbm_gain", "teacher", "mlp_sup", "mlp_distilled", "patience"]:
    cells = []
    for gr in GRAPHS:
        t = fw[gr].dropna(subset=["recall@100"]).sort_values("L")
        r = op[(op.method == m) & (op.graph == gr) & (op.target == 0.99)].iloc[0]
        x = np.exp(np.interp(r.recall, t["recall@100"], np.log(t.ndis)))
        matched[(m, gr)] = r.ndis / x
        cells.append(f"{r.ndis / x:.2f}")
    rows.append(f"{MNAME[m]} & " + " & ".join(cells) + " \\\\")
write("matched_099.tex", "\n".join(rows) + "\n")
print({k: round(v, 3) for k, v in matched.items()})

# ---------------------------------------------------------------- GIST1M (weeks 3-5 rerun, results/week5_gist*)
# Live latency of the distilled MLP rule (lean observer, wide beam) against fixed width at k = 1, 10, 100.
# Fixed width overshoots its target because L moves in coarse steps, so besides the speedup over the calibrated
# width we report a matched-recall speedup: the week-3 fixed-width test curve (log latency and log ndis vs recall@k,
# same VM, scaled to this run's fixed-width timing at the calibrated width) interpolated at the MLP's own recall.
GL = pd.read_csv(RES / "week5_gist" / "lean_latency_summary.csv")
GE = pd.read_csv(RES / "week5_gist" / "latency_summary.csv")
BNAME = {"patience": "patience", "fixed_budget": "budget"}
gist = []
for (k, gr, tgt), d in GL.groupby(["k", "graph", "target"]):
    fwl = d[d.method == "fixed_width"].iloc[0]
    m = d[d.role == "distilled MLP, lean wide beam"].iloc[0]
    c = pd.read_csv(RES / "week3" / f"gist_fixed_width_{gr}_test.csv").dropna(subset=[f"recall@{k}"]).sort_values("L")
    i = int(np.argmin(np.abs(c.ndis.values - fwl.ndis_mean)))
    scale = fwl.latency_us_mean / (c.latency_ms.iloc[i] * 1e3)
    rc = c[f"recall@{k}"].values
    lat = np.exp(np.interp(m.recall, rc, np.log(c.latency_ms.values * 1e3))) * scale
    nd = np.exp(np.interp(m.recall, rc, np.log(c.ndis.values)))
    b = GE[(GE.k == k) & (GE.graph == gr) & (GE.target == tgt) & (GE.role == "fastest baseline")]
    gist.append(dict(k=k, graph=gr, target=tgt, fw_recall=fwl.recall, fw_us=fwl.latency_us_mean, mlp_recall=m.recall,
                     mlp_us=m.latency_us_mean, speedup=m.speedup_vs_fixed_width, matched=lat / m.latency_us_mean,
                     matched_work=m.ndis_mean / nd,
                     base=BNAME.get(b.method.iloc[0]) if len(b) else None,
                     base_recall=b.recall.iloc[0] if len(b) else np.nan,
                     base_speedup=b.speedup_vs_fixed_width.iloc[0] if len(b) else np.nan))
gist = pd.DataFrame(gist).sort_values(["k", "target", "graph"], key=lambda s: s.map(GRAPHS.index) if s.name == "graph" else s)
rows, last = [], None
for r in gist.itertuples():
    if last is not None and r.k != last:
        rows.append("\\midrule")
    last = r.k
    miss = "" if r.mlp_recall >= r.target - 5e-4 else "$^\\dagger$"
    base = f"{r.base_speedup:.2f} ({r.base}, {r.base_recall:.3f})" if isinstance(r.base, str) else "--"
    rows.append(f"{r.k} & {GNAME[r.graph]} & {r.target:.2f} & {r.fw_recall:.3f} & {r.fw_us / 1e3:.2f} & "
                f"{r.mlp_recall:.3f}{miss} & {r.mlp_us / 1e3:.2f} & {r.speedup:.2f} & \\textbf{{{r.matched:.2f}}} & "
                f"{r.matched_work:.2f} & {base} \\\\")
write("gist_latency.tex", "\n".join(rows) + "\n")
print(gist[["k", "graph", "target", "speedup", "matched", "matched_work"]].round(3).to_string(index=False))

# hybrid rule with and without the two beam-width features (k = 100)
HA = pd.read_csv(RES / "week5_gist" / "lean_latency_summary.csv")
HN = pd.read_csv(RES / "week5_gist_nobeam" / "lean_latency_summary.csv")
rows = []
for tgt in (0.95, 0.99):
    for gr in GRAPHS:
        cells = []
        for H in (HA, HN):
            h = H[(H.k == 100) & (H.graph == gr) & (H.target == tgt) & (H.role == "distilled MLP, hybrid")]
            if h.empty:
                cells += ["--"] * 3
                continue
            h = h.iloc[0]
            miss = "" if h.recall >= tgt - 5e-4 else "$^\\dagger$"
            cells += [f"{int(h.L)}", f"{h.recall:.3f}{miss}", f"{h.speedup_vs_fixed_width:.2f}"]
        rows.append(f"{tgt:.2f} & {GNAME[gr]} & " + " & ".join(cells) + " \\\\")
write("gist_nobeam.tex", "\n".join(rows) + "\n")

# figure: matched-recall speedup against k
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
GCOL = {"hnsw": "#2f6fb3", "vamana": "#c4532d", "nsg": "#2e8b57"}
for ax, tgt in zip(axes, (0.95, 0.99)):
    for gr in GRAPHS:
        s = gist[(gist.graph == gr) & (gist.target == tgt)].sort_values("k")
        ax.plot(s.k, s.matched, marker="o", ms=4, lw=1.5, color=GCOL[gr], label=GNAME[gr])
    ax.axhline(1.0, color="0.4", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("k")
    ax.set_title(f"target recall@k {tgt}", fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("speedup over fixed width\nat matched recall")
axes[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "gist_speedup_vs_k.pdf", bbox_inches="tight")
print("wrote", FIG / "gist_speedup_vs_k.pdf")

# GIST1M graphs
gg = pd.read_csv(RES / "week3" / "gist_graphs.csv")
rows = []
for r in gg.itertuples():
    p = json.loads(r.params)
    rows.append(f"{GNAME[r.graph]} & {', '.join(f'{k}={v}' for k, v in p.items()).replace('_', chr(92) + '_')} & {r.avg_out_degree:.1f} & "
                f"{r.reachable_from_entry:.3f} & {r.build_minutes:.1f} \\\\")
write("gist_graphs.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- DBpedia-OpenAI-1M (weeks 3-5, results/week5_dbpedia)
# Same matched-recall comparison as GIST1M (tools/matched_recall.py computes the same numbers). Where the MLP's test
# recall is below the lowest recall fixed width reaches (L >= k, so k=100 at 0.95), there is no same-recall point:
# the row is marked and left out of the ranges quoted in the text.
def matched_table(ds):
    L5 = pd.read_csv(RES / f"week5_{ds}" / "lean_latency_summary.csv")
    E5 = pd.read_csv(RES / f"week5_{ds}" / "latency_summary.csv")
    out = []
    for (k, gr, tgt), d in L5.groupby(["k", "graph", "target"]):
        fwl = d[d.method == "fixed_width"].iloc[0]
        m = d[d.role == "distilled MLP, lean wide beam"].iloc[0]
        c = pd.read_csv(RES / "week3" / f"{ds}_fixed_width_{gr}_test.csv").dropna(subset=[f"recall@{k}"]).sort_values("L")
        i = int(np.argmin(np.abs(c.ndis.values - fwl.ndis_mean)))
        scale = fwl.latency_us_mean / (c.latency_ms.iloc[i] * 1e3)
        rc = c[f"recall@{k}"].values
        lat = np.exp(np.interp(m.recall, rc, np.log(c.latency_ms.values * 1e3))) * scale
        nd = np.exp(np.interp(m.recall, rc, np.log(c.ndis.values)))
        b = E5[(E5.k == k) & (E5.graph == gr) & (E5.target == tgt) & (E5.role == "fastest baseline")]
        out.append(dict(k=k, graph=gr, target=tgt, fw_recall=fwl.recall, fw_us=fwl.latency_us_mean, mlp_recall=m.recall,
                        mlp_us=m.latency_us_mean, speedup=m.speedup_vs_fixed_width, matched=lat / m.latency_us_mean,
                        matched_work=m.ndis_mean / nd, extrapolated=bool(m.recall < rc.min()),
                        base=BNAME.get(b.method.iloc[0]) if len(b) else None,
                        base_recall=b.recall.iloc[0] if len(b) else np.nan,
                        base_speedup=b.speedup_vs_fixed_width.iloc[0] if len(b) else np.nan))
    return pd.DataFrame(out).sort_values(["k", "target", "graph"],
                                         key=lambda s: s.map(GRAPHS.index) if s.name == "graph" else s)


dbp = matched_table("dbpedia")
rows, last = [], None
for r in dbp.itertuples():
    if last is not None and r.k != last:
        rows.append("\\midrule")
    last = r.k
    miss = "" if r.mlp_recall >= r.target - 5e-4 else "$^\\dagger$"
    fwmiss = "" if r.fw_recall >= r.target - 5e-4 else "$^\\dagger$"
    mt = f"{r.matched:.2f}$^\\ddagger$" if r.extrapolated else f"\\textbf{{{r.matched:.2f}}}"
    base = f"{r.base_speedup:.2f} ({r.base}, {r.base_recall:.3f})" if isinstance(r.base, str) else "--"
    rows.append(f"{r.k} & {GNAME[r.graph]} & {r.target:.2f} & {r.fw_recall:.3f}{fwmiss} & {r.fw_us / 1e3:.2f} & "
                f"{r.mlp_recall:.3f}{miss} & {r.mlp_us / 1e3:.2f} & {r.speedup:.2f} & {mt} & "
                f"{r.matched_work:.2f} & {base} \\\\")
write("dbpedia_latency.tex", "\n".join(rows) + "\n")
print(dbp[["k", "graph", "target", "speedup", "matched", "matched_work", "extrapolated"]].round(3).to_string(index=False))

# per-k matched-recall range, GIST1M vs DBpedia (rows without a same-recall point left out)
gist["extrapolated"] = False
rows = []
for k in (1, 10, 100):
    cells = []
    for T in (gist, dbp):
        d = T[(T.k == k) & ~T.extrapolated]
        cells += [f"{d.matched.min():.2f}--{d.matched.max():.2f}", f"{d.matched.median():.2f}",
                  f"{d.matched_work.min():.2f}--{d.matched_work.max():.2f}"]
    rows.append(f"{k} & " + " & ".join(cells) + " \\\\")
write("dbpedia_vs_gist.tex", "\n".join(rows) + "\n")

# DBpedia graphs (NSG is built on the exact 200-NN graph, so the NN-Descent parameters are unused)
gg = pd.read_csv(RES / "week3" / "dbpedia_graphs.csv")
rows = []
for r in gg.itertuples():
    p = json.loads(r.params)
    if r.graph == "nsg":
        p = {"kNN": f"exact {p['K']}-NN", "L": p["L"], "R": p["R"], "C": p["C"]}
    rows.append(f"{GNAME[r.graph]} & {', '.join(f'{k}={v}' for k, v in p.items()).replace('kNN=', '').replace('_', chr(92) + '_')} & "
                f"{r.avg_out_degree:.1f} & {r.reachable_from_entry:.3f} & {r.build_minutes:.1f} \\\\")
write("dbpedia_graphs.tex", "\n".join(rows) + "\n")

# figure: matched-recall speedup against k, DBpedia (solid) and GIST1M (dashed)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, tgt in zip(axes, (0.95, 0.99)):
    for gr in GRAPHS:
        s = dbp[(dbp.graph == gr) & (dbp.target == tgt) & ~dbp.extrapolated].sort_values("k")
        ax.plot(s.k, s.matched, marker="o", ms=4, lw=1.5, color=GCOL[gr], label=f"{GNAME[gr]}, DBpedia")
        s = gist[(gist.graph == gr) & (gist.target == tgt)].sort_values("k")
        ax.plot(s.k, s.matched, marker="s", ms=3, lw=1.0, ls="--", alpha=0.55, color=GCOL[gr], label=f"{GNAME[gr]}, GIST1M")
    ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("k")
    ax.set_title(f"target recall@k {tgt}", fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)
axes[0].set_ylabel("speedup over fixed width\nat matched recall")
axes[1].legend(frameon=False, fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "dbpedia_speedup_vs_k.pdf", bbox_inches="tight")
print("wrote", FIG / "dbpedia_speedup_vs_k.pdf")
# ---------------------------------------------------------------- SIFT1M -> GIST1M transfer (results/transfer_sift_gist)
# Distilled MLP, k = 100. Frozen: SIFT1M weights and thresholds. xsift: SIFT1M weights, threshold recalibrated on
# GIST1M cal. renorm: xsift with feature mean/std recomputed on GIST1M train traces. Work: test distance evaluations at
# the calibrated setting (offline replay); live: matched-recall speedup over fixed width (tools/transfer_matched_recall.py).
FZ = pd.read_csv(RES / "transfer_sift_gist" / "frozen.csv")
LM = pd.read_csv(RES / "transfer_sift_gist" / "live_matched_recall.csv")
OPV = {v: pd.read_csv(RES / d / "operating_points.csv") for v, d in
       [("native", "week5_gist"), ("xsift", "week5_gist_xsift"), ("renorm", "week5_gist_xsift_renorm")]}
def op(v, gr, tgt, m):
    o = OPV[v]; r = o[(o.k == 100) & (o.graph == gr) & (o.target == tgt) & (o.method == m) & o.train.isin(["pooled", "-"])]
    return r.iloc[0] if len(r) and r.status.iloc[0] == "ok" else None
rows = []
for tgt in (0.95, 0.99):
    for gr in GRAPHS:
        nat, xs, rn, pt = (op("native", gr, tgt, "mlp_distilled"), op("xsift", gr, tgt, "mlp_distilled"),
                           op("renorm", gr, tgt, "mlp_distilled"), op("native", gr, tgt, "patience"))
        if nat is None or xs is None: continue
        fz = FZ[(FZ.variant == "xsift") & (FZ.model == "mlp_distilled") & (FZ.graph == gr) & (FZ.target == tgt)].recall.iloc[0]
        lm = LM[(LM.graph == gr) & (LM.target == tgt) & (LM.role == "distilled MLP, lean wide beam")].set_index("variant").matched
        rows.append(f"{tgt:.2f} & {GNAME[gr]} & {fz:.3f} & {nat.ndis:,.0f} & {xs.ndis:,.0f} ({100 * (xs.ndis / nat.ndis - 1):+.1f}\\%) & "
                    f"{rn.ndis:,.0f} & {pt.ndis:,.0f} & {lm['native']:.2f} & {lm['xsift']:.2f} \\\\")
write("transfer_gist.tex", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Yandex T2I-1M: text queries, image base (results/week5_t2i)
# Same matched-recall comparison as GIST1M and DBpedia, plus the per-query difficulty spread across datasets
# (tools/difficulty_spread.py --summary-only: week-3 trace_summary.csv, the same source for every dataset).
t2i = matched_table("t2i")
rows, last = [], None
for r in t2i.itertuples():
    if last is not None and r.k != last:
        rows.append("\\midrule")
    last = r.k
    miss = "" if r.mlp_recall >= r.target - 5e-4 else "$^\\dagger$"
    fwmiss = "" if r.fw_recall >= r.target - 5e-4 else "$^\\dagger$"
    mt = f"{r.matched:.2f}$^\\ddagger$" if r.extrapolated else f"\\textbf{{{r.matched:.2f}}}"
    base = f"{r.base_speedup:.2f} ({r.base}, {r.base_recall:.3f})" if isinstance(r.base, str) else "--"
    rows.append(f"{r.k} & {GNAME[r.graph]} & {r.target:.2f} & {r.fw_recall:.3f}{fwmiss} & {r.fw_us / 1e3:.2f} & "
                f"{r.mlp_recall:.3f}{miss} & {r.mlp_us / 1e3:.2f} & {r.speedup:.2f} & {mt} & "
                f"{r.matched_work:.2f} & {base} \\\\")
write("t2i_latency.tex", "\n".join(rows) + "\n")
print(t2i[["k", "graph", "target", "speedup", "matched", "matched_work", "extrapolated"]].round(3).to_string(index=False))

gg = pd.read_csv(RES / "week3" / "t2i_graphs.csv")
rows = []
for r in gg.itertuples():
    p = json.loads(r.params)
    if r.graph == "nsg":
        p = {"kNN": f"exact {p['K']}-NN", "L": p["L"], "R": p["R"], "C": p["C"]}
    rows.append(f"{GNAME[r.graph]} & {', '.join(f'{k}={v}' for k, v in p.items()).replace('kNN=', '').replace('_', chr(92) + '_')} & "
                f"{r.avg_out_degree:.1f} & {r.reachable_from_entry:.3f} & {r.build_minutes:.1f} \\\\")
write("t2i_graphs.tex", "\n".join(rows) + "\n")

# difficulty spread (p95/p50 of per-query oracle work) next to the matched-recall gain, per dataset and k
DSN = {"sift": "SIFT1M", "gist": "GIST1M", "dbpedia": "DBpedia", "t2i": "T2I (text$\\to$image)"}
SP = pd.read_csv(RES / "difficulty_spread" / "spread.csv")
MR = {"sift": pd.read_csv(RES / "week5" / "matched_recall.csv"), "gist": gist.rename(columns={"matched": "matched_speedup"}),
      "dbpedia": dbp[~dbp.extrapolated].rename(columns={"matched": "matched_speedup"}),
      "t2i": t2i[~t2i.extrapolated].rename(columns={"matched": "matched_speedup"})}
rows, pts = [], []
for k in (1, 10, 100):
    for ds in ("sift", "gist", "dbpedia", "t2i"):
        s = SP[(SP.ds == ds) & (SP.k == k)]
        m = MR[ds][MR[ds].k == k]
        if not len(s):
            continue
        sp = f"{s.p95_p50.median():.1f} ({s.p95_p50.min():.1f}--{s.p95_p50.max():.1f})"
        if len(m):
            g = f"{m.matched_work.median():.2f} & {m.matched_speedup.median():.2f} & {m.matched_speedup.min():.2f}--{m.matched_speedup.max():.2f}"
            for r in m.itertuples():
                pts.append(dict(ds=ds, k=k, spread=float(s[s.graph == r.graph].p95_p50.iloc[0]),
                                work=r.matched_work, speedup=r.matched_speedup))
        else:
            g = "-- & -- & --"
        rows.append(f"{k} & {DSN[ds]} & {s.p50.median():,.0f} & {sp} & {g} \\\\")
    if k != 100:
        rows.append("\\midrule")
write("spread_vs_gain.tex", "\n".join(rows) + "\n")
PTS = pd.DataFrame(pts)
from scipy.stats import spearmanr
RHO = {c: spearmanr(PTS.spread, PTS[c]) for c in ("work", "speedup")}
print("spread vs gain, Spearman over", len(PTS), "settings:", {c: (round(r.statistic, 2), round(r.pvalue, 4)) for c, r in RHO.items()})
(TAB / "spread_rho.tex").write_text(f"\\newcommand{{\\rhowork}}{{{RHO['work'].statistic:.2f}}}"
                                   f"\\newcommand{{\\rhospeed}}{{{RHO['speedup'].statistic:.2f}}}"
                                   f"\\newcommand{{\\nspread}}{{{len(PTS)}}}\n")

DCOL = {"sift": "#7f7f7f", "gist": "#2f6fb3", "dbpedia": "#2e8b57", "t2i": "#c4213a"}
KMK = {1: "o", 10: "s", 100: "^"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
for ax, col, lab in zip(axes, ("work", "speedup"), ("MLP work / fixed width\nat matched recall", "speedup over fixed width\nat matched recall")):
    for (ds, k), d in PTS.groupby(["ds", "k"]):
        ax.scatter(d.spread, d[col], s=18, marker=KMK[k], color=DCOL[ds], alpha=0.8, lw=0)
    ax.axhline(1.0, color="0.4", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("difficulty spread: p95 / median oracle work")
    ax.set_ylabel(lab)
    ax.set_title(f"Spearman $\\rho$ = {RHO[col].statistic:.2f}", fontsize=9)
    ax.grid(alpha=0.3, lw=0.5)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=DCOL[d], marker="o", ls="", label=DSN[d].replace(" (text$\\to$image)", " (text to image)")) for d in DCOL] + \
    [Line2D([], [], color="0.3", marker=KMK[k], ls="", label=f"k={k}") for k in KMK]
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
for ax in axes:
    ax.xaxis.set_major_locator(FixedLocator([2, 3, 4, 6, 10])); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(ScalarFormatter())
fig.legend(handles=h, frameon=False, fontsize=7, ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(FIG / "spread_vs_gain.pdf", bbox_inches="tight")
print("wrote", FIG / "spread_vs_gain.pdf")
