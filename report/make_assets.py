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
