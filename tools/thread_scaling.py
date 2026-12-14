"""Does learned early stopping still pay off under multi-threaded, batched search?

Every live timing in weeks 3 to 5 is one thread, one query at a time. This script runs the same C++ search (week-3
gtrace traversal + week-5 lean observer + week-4 C++ MLP, built from the week-5 notebook's own sources) with the
queries spread over T OpenMP threads, for T in 1, 4, 8, 16, 30, and measures throughput (QPS) and per-query tail
latency for

  - fixed width at a grid of beam widths L around every learned rule's recall (the equal-recall reference),
  - the distilled MLP rule in the wide beam (lean observer, L 2,048) and the hybrid rule (MLP inside beam L),
    at the thresholds and widths week 5 calibrated for recall targets 0.95 and 0.99.

Equal recall: per (dataset, k, graph, threads) the fixed-width QPS is interpolated (log QPS, linear in recall) at the
MLP rule's own test recall, from fixed-width runs on the same graph, the same machine and the same thread count.
speedup = MLP QPS / interpolated fixed-width QPS. Tail latency is matched the same way.

Two execution modes:
  stream  one parallel loop over all queries, dynamic scheduling, one query per grab (maximum throughput);
  batch   queries in synchronous batches of B (one barrier per batch), B = T and B = 8T, at the largest T only:
          the batch waits for its slowest query, which is where adaptive stopping could lose its gain.

Memory bandwidth: a STREAM triad gives the box's bandwidth per thread count; each run's touched base-vector bytes
per second (QPS x mean distance evaluations x d x 4 bytes) is reported next to it.

Inputs (under --root, the ANN_ROOT layout): data/{ds}/{base,query}.npy, gt/{ds}/test_I.npy,
indexes/week3_csr/{ds}_{graph}.npz, models/{ds}/k{k}/mlp_distilled/{train}/mlp.bin and the week-5 table
results/week5{_ds}/lean_latency_summary.csv (from --root if present, else from this repository).
Outputs: results/throughput/ (runs.csv, pilot.csv, stream.csv, equal_recall.csv, figures, run_record.json).
Resumable: each (dataset, k, graph) writes its own part file in --root/cache/throughput/.

  python tools/thread_scaling.py --root ~/ann_project                 # every dataset that has inputs
  python tools/thread_scaling.py --root /tmp/tp --smoke               # synthetic end-to-end test
"""
import argparse, glob, hashlib, json, os, platform, shutil, subprocess, sys, sysconfig, time
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPHS = ['hnsw', 'vamana', 'nsg']
L_GRID = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]   # week-3 fixed-width grid
CAP = {'sift': 8192, 'gist': 65536, 'dbpedia': 65536}      # week-3 work caps (the trace .json overrides)
L_TRACE = 2048
W5_DIR = {'sift': 'week5', 'gist': 'week5_gist', 'dbpedia': 'week5_dbpedia', 'toy': 'week5_toy'}
ROLES = {'distilled MLP, lean wide beam': 'mlp_wide', 'distilled MLP, hybrid': 'mlp_hybrid'}

# ------------------------------------------------------------------------------------------------ C++ module
BATCH_EXT = r'''
// ---------------------------------------------------------------------------------------------------------
// Multi-threaded throughput: queries spread over OpenMP threads (one query per grab), per-query latency inside
// each thread, wall time around the whole parallel loop. Policies: 0 fixed width (L = param), 5 MLP with the lean
// observer in beam L (tau = param), 4 patience with the lean observer.
#include <atomic>

template <class F>
static void run_one(const Graph &g, const float *q, int k, int policy, double param, int L, int64_t cap,
                    Scratch &S, MlpStudent &mlp, int64_t &ndis, F &&emit) {
    int64_t hops; int upn;
    if (policy == 0 || policy == 1) {
        FixedObs obs; obs.k = k;
        int Lw = policy == 0 ? std::max((int)param, k) : std::max(L, k);
        int64_t cw = policy == 0 ? cap : std::min<int64_t>(cap, (int64_t)param);
        search(g, q, Lw, cw, S, obs, ndis, hops, upn);
        emit(obs.top);
    } else {
        LeanObs obs; obs.k = k; obs.heap.reserve(k + 1);
        obs.policy = policy - 2; obs.param = (float)param; obs.mlp = &mlp;
        search(g, q, std::max(L, k), cap, S, obs, ndis, hops, upn);
        vector<DI> top(obs.heap.size());
        for (size_t j = 0; j < obs.heap.size(); j++) top[j] = DI(obs.heap[j].d, obs.heap[j].id);
        std::sort(top.begin(), top.end());
        emit(top);
    }
}

// order: query indices to run (e.g. several shuffled rounds of the query set). batch <= 0: one parallel loop over
// all of them; batch = B: consecutive groups of B with a barrier after each. Ids are returned for slots < n_ids.
static py::dict batch_search(const Graph &g, py::array_t<float, py::array::c_style | py::array::forcecast> Q,
                             py::array_t<int64_t, py::array::c_style | py::array::forcecast> order, int k, int policy,
                             double param, int L, int64_t cap, std::string mlp_path, int nthreads, int64_t batch,
                             int64_t n_ids) {
    if (Q.ndim() != 2 || Q.shape(1) != g.d) throw std::runtime_error("queries have the wrong shape");
    MlpStudent proto;
    if ((policy == 3 || policy == 5) && !proto.load(mlp_path.c_str())) throw std::runtime_error("cannot load " + mlp_path);
    if (policy == 2 || policy == 3) throw std::runtime_error("use the lean policies 4 and 5");
    int64_t M = order.size(), nq = Q.shape(0);
    const int64_t *ord = order.data();
    for (int64_t i = 0; i < M; i++) if (ord[i] < 0 || ord[i] >= nq) throw std::runtime_error("order out of range");
    n_ids = std::min(n_ids, M);
    if (batch <= 0) batch = M;
    int64_t nb = (M + batch - 1) / batch;
    py::array_t<int64_t> I({n_ids, (int64_t)k});
    py::array_t<int64_t> nd(M);
    py::array_t<float> lat(M);
    py::array_t<double> bwall(nb);
    int64_t *pI = I.mutable_data(), *pnd = nd.mutable_data();
    float *plat = lat.mutable_data();
    double *pbw = bwall.mutable_data();
    const float *qp = Q.data();
    if (nthreads <= 0) nthreads = omp_get_max_threads();
    double wall = 0.0;
    {
        py::gil_scoped_release rel;
        std::chrono::steady_clock::time_point t0, tb;
#pragma omp parallel num_threads(nthreads)
        {
            Scratch S(g.n);                       // per-thread visited tags, allocated outside the timed region
            MlpStudent mlp = proto;
#pragma omp barrier
#pragma omp single
            t0 = std::chrono::steady_clock::now();
            for (int64_t b = 0; b < nb; b++) {
                int64_t lo = b * batch, hi = std::min(M, lo + batch);
#pragma omp single
                tb = std::chrono::steady_clock::now();
#pragma omp for schedule(dynamic, 1)
                for (int64_t s = lo; s < hi; s++) {
                    int64_t i = ord[s], ndis = 0;
                    auto a = std::chrono::steady_clock::now();
                    run_one(g, qp + i * g.d, k, policy, param, L, cap, S, mlp, ndis, [&](const vector<DI> &top) {
                        if (s < n_ids)
                            for (int j = 0; j < k; j++) pI[s * k + j] = j < (int)top.size() ? top[j].second : -1;
                    });
                    auto e = std::chrono::steady_clock::now();
                    plat[s] = (float)std::chrono::duration<double, std::micro>(e - a).count();
                    pnd[s] = ndis;
                }
#pragma omp single
                pbw[b] = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
            }
#pragma omp single
            wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
    }
    py::dict out;
    out["I"] = I; out["ndis"] = nd; out["latency_us"] = lat; out["batch_wall_s"] = bwall; out["wall_s"] = wall;
    return out;
}

// STREAM triad a = b + s * c over n doubles per array, first-touch initialised by the same threads; best of reps.
static double stream_triad(int nthreads, int64_t n, int reps) {
    double *a = (double *)std::malloc(n * sizeof(double)), *b = (double *)std::malloc(n * sizeof(double)),
           *c = (double *)std::malloc(n * sizeof(double));
    if (!a || !b || !c) throw std::runtime_error("stream_triad: out of memory");
    double best = 0.0;
    {
        py::gil_scoped_release rel;
#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int64_t i = 0; i < n; i++) { a[i] = 0.0; b[i] = 1.0; c[i] = 2.0; }
        for (int r = 0; r < reps; r++) {
            auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for num_threads(nthreads) schedule(static)
            for (int64_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::max(best, 3.0 * n * sizeof(double) / s / 1e9);
        }
    }
    volatile double sink = a[n / 2]; (void)sink;
    std::free(a); std::free(b); std::free(c);
    return best;
}

PYBIND11_MODULE(gbatch, m) {
    gsearch_bindings(m);
    m.def("batch_search", &batch_search, py::arg("graph"), py::arg("queries"), py::arg("order"), py::arg("k"),
          py::arg("policy"), py::arg("param"), py::arg("L"), py::arg("cap"), py::arg("mlp_path") = std::string(),
          py::arg("nthreads") = 1, py::arg("batch") = 0, py::arg("n_ids") = 0);
    m.def("stream_triad", &stream_triad, py::arg("nthreads"), py::arg("n"), py::arg("reps") = 5);
}
'''


def week5_sources():
    """gtrace.cpp and the week-5 gsearch extension exactly as week5_evaluation.ipynb compiles them."""
    nb = json.load(open(f'{REPO}/week5_evaluation.ipynb'))
    cell = next(''.join(c['source']) for c in nb['cells'] if 'GSEARCH_EXT = r' in ''.join(c['source']))
    ns = {}
    for start, end in [("GSEARCH_EXT = r'''", "'''\n"), ('def gsearch_source(', '\ndef build_gsearch')]:
        a = cell.index(start)
        b = cell.index(end, a + len(start) + 3) + (len(end) if end == "'''\n" else 0)
        exec(cell[a:b], ns)
    gtrace = open(f'{REPO}/src/gtrace.cpp').read()
    return ns['gsearch_source'](gtrace).replace('PYBIND11_MODULE(gsearch, m) {', 'static void gsearch_bindings(py::module_ &m) {')


def build_module(root):
    import pybind11
    d = f'{root}/_local/tpsrc'; os.makedirs(d, exist_ok=True)
    shutil.copy(f'{REPO}/src/mlp_student.hpp', f'{d}/mlp_student.hpp')
    src = week5_sources() + BATCH_EXT
    open(f'{d}/gbatch.cpp', 'w').write(src)
    ext = sysconfig.get_config_var('EXT_SUFFIX')
    tag = hashlib.sha256((src + open(f'{d}/mlp_student.hpp').read()).encode()).hexdigest()[:16]
    so = f'{d}/gbatch{ext}'
    if not os.path.exists(f'{so}.{tag}'):
        t = time.time()
        subprocess.run(['g++', '-O3', '-std=c++17', '-fvisibility=hidden', '-mavx2', '-mfma', '-fopenmp', '-shared', '-fPIC',
                        '-w', '-I' + pybind11.get_include(), '-I' + sysconfig.get_paths()['include'], '-I' + d,
                        f'{d}/gbatch.cpp', '-o', so], check=True)
        open(f'{so}.{tag}', 'w').write('built\n')
        print(f'compiled gbatch in {time.time() - t:.0f}s', flush=True)
    sys.path.insert(0, d)
    import gbatch
    return gbatch, tag


# ------------------------------------------------------------------------------------------------ inputs
def load_graph(gb, root, ds, g, base):
    z = np.load(f'{root}/indexes/week3_csr/{ds}_{g}.npz')
    G = gb.Graph(base, z['offsets'], z['neighbors'], int(z['entry']))
    up = {f[6:]: z[f] for f in z.files if f.startswith('upper_')}
    if up:
        G.set_hnsw_upper(up['neighbors'], up['offsets'], up['cum_nneighbor_per_level'], up['levels'],
                         int(up['entry_point']), int(up['max_level']))
    return G


def summary_table(root, ds):
    for base in [root, REPO]:
        p = f'{base}/results/{W5_DIR[ds]}/lean_latency_summary.csv'
        if os.path.exists(p):
            return pd.read_csv(p), p
    return None, None


def cap_for(root, ds):
    p = f'{root}/traces/week3/{ds}/hnsw/k100/test.json'
    return int(json.load(open(p)).get('cap', CAP[ds])) if os.path.exists(p) else CAP.get(ds, 65536)


def learned_configs(S, root, ds, k, g):
    """The week-5 calibrated MLP settings (wide beam and hybrid) for this (k, graph), both targets."""
    out = []
    for _, r in S[(S.ds == ds) & (S.k == k) & (S.graph == g) & S.role.isin(list(ROLES))].iterrows():
        mp = f'{root}/models/{ds}/k{k}/{r.method}/{r.train}/mlp.bin'
        if not os.path.exists(mp):
            print(f'  missing {mp}: {r.role} @ {r.target} skipped'); continue
        out.append({'config': f'{ROLES[r.role]}@{r.target}', 'family': ROLES[r.role], 'target': float(r.target),
                    'policy': 5, 'param': float(r.param), 'L': int(r.L), 'mlp_path': mp,
                    'w5_recall': float(r.recall), 'w5_latency_us_1thread': float(r.latency_us_mean)})
    return out


def fw_config(L, target=np.nan):
    return {'config': f'fixed_width_L{L}', 'family': 'fixed_width', 'target': target, 'policy': 0, 'param': float(L),
            'L': int(L), 'mlp_path': ''}


# ------------------------------------------------------------------------------------------------ timing
def recall_of(I, gt, k):
    hit = np.zeros(len(I), np.int64)
    for s in range(0, len(I), 2000):
        hit[s:s + 2000] = (I[s:s + 2000, :, None] == gt[s:s + 2000, None, :k]).any(2).sum(1)
    return hit / k


def run(gb, G, Q, c, k, cap, threads, order, batch=0, n_ids=0):
    return gb.batch_search(G, Q, order, k, c['policy'], c['param'], c['L'], cap, c['mlp_path'], threads, batch, n_ids)


def pilot(gb, G, Q, gt, k, cap, cfgs, threads):
    """Every candidate once, all queries in order: recall, work per query (both deterministic) and a cost estimate."""
    rows, nd = [], {}
    order = np.arange(len(Q), dtype=np.int64)
    for c in cfgs:
        r = run(gb, G, Q, c, k, cap, threads, order, 0, len(Q))
        nd[c['config']] = r['ndis'].copy()
        rows.append({**{x: c[x] for x in ['config', 'family', 'target', 'L', 'param']}, 'recall': recall_of(r['I'], gt, k).mean(),
                     'ndis_mean': r['ndis'].mean(), 'cpu_us_per_query': r['latency_us'].mean(), 'pilot_threads': threads})
    return pd.DataFrame(rows), nd


def pick_widths(P, learned):
    """Fixed-width L values bracketing every learned rule's recall, plus their neighbours (for interpolation)."""
    fw = P[P.family == 'fixed_width'].sort_values('L').reset_index(drop=True)
    keep = set()
    for r in learned.recall:
        below, above = fw.index[fw.recall < r], fw.index[fw.recall >= r]
        lo = below.max() if len(below) else 0
        hi = above.min() if len(above) else len(fw) - 1
        keep |= set(range(max(lo - 1, 0), min(hi + 1, len(fw) - 1) + 1))
    return sorted(int(fw.L[i]) for i in keep)


def time_block(gb, G, Q, k, cap, cfgs, nd_ref, threads, mode_batches, repeats, min_s, cost_us, rng, meta):
    rows = []
    nq = len(Q)
    for rep in range(repeats):
        for ci in rng.permutation(len(cfgs)):
            c = cfgs[ci]
            for mode, batch in mode_batches:
                # enough rounds over the query set for >= min_s of wall time at this thread count
                rounds = max(1, int(np.ceil(min_s * threads / max(nq * cost_us[c['config']] * 1e-6, 1e-9))))
                order = np.concatenate([rng.permutation(nq) for _ in range(rounds)]).astype(np.int64)
                load = os.getloadavg()[0]
                r = run(gb, G, Q, c, k, cap, threads, order, batch, 0)
                assert np.array_equal(r['ndis'], nd_ref[c['config']][order]), f'{c["config"]}: work differs from the pilot'
                lat = r['latency_us']
                rows.append({**meta, **{x: c[x] for x in ['config', 'family', 'target', 'L', 'param']},
                             'threads': threads, 'mode': mode, 'batch': batch, 'repeat': rep, 'rounds': rounds,
                             'n_queries': len(order), 'wall_s': r['wall_s'], 'qps': len(order) / r['wall_s'],
                             'lat_mean_us': lat.mean(), 'lat_p50_us': np.percentile(lat, 50), 'lat_p95_us': np.percentile(lat, 95),
                             'lat_p99_us': np.percentile(lat, 99), 'lat_max_us': lat.max(),
                             'batch_wall_mean_ms': r['batch_wall_s'].mean() * 1e3 if batch else np.nan,
                             'ndis_mean': r['ndis'].mean(), 'loadavg_1m_before': load})
    return rows


# ------------------------------------------------------------------------------------------------ analysis
def interp_at(x, xs, ys, larger_is_better=True):
    """log-linear interpolation of ys over xs (recall) at x; NaN outside the measured range."""
    o = np.argsort(xs); xs, ys = np.asarray(xs)[o], np.asarray(ys)[o]
    if len(xs) < 2 or x < xs[0] - 1e-12 or x > xs[-1] + 1e-12:
        return np.nan
    # equal recall at two widths (recall moves in steps of 1/(nq k)): keep the faster point, i.e. the smaller width
    # for QPS. Callers pass larger_is_better=False for latencies, where the smaller value is the faster point.
    u = np.unique(xs)
    best = [ys[xs == v].max() if larger_is_better else ys[xs == v].min() for v in u]
    return float(np.exp(np.interp(x, u, np.log(best))))


def analyse(R, P, bw, out):
    agg = (R.groupby(['ds', 'k', 'graph', 'config', 'family', 'target', 'L', 'threads', 'mode', 'batch'], dropna=False)
           .agg(qps=('qps', 'median'), qps_min=('qps', 'min'), qps_max=('qps', 'max'), lat_mean_us=('lat_mean_us', 'median'),
                lat_p50_us=('lat_p50_us', 'median'), lat_p95_us=('lat_p95_us', 'median'), lat_p99_us=('lat_p99_us', 'median'),
                batch_wall_mean_ms=('batch_wall_mean_ms', 'median'), ndis_mean=('ndis_mean', 'first'), repeats=('repeat', 'nunique'),
                loadavg_max=('loadavg_1m_before', 'max'))
           .reset_index())
    agg = agg.merge(P[['ds', 'k', 'graph', 'config', 'recall', 'dim']], on=['ds', 'k', 'graph', 'config'], how='left')
    agg['vector_GBps'] = agg.qps * agg.ndis_mean * agg.dim * 4 / 1e9
    agg = agg.merge(bw.rename(columns={'GBps': 'stream_GBps'}), on='threads', how='left')
    agg['frac_of_stream'] = agg.vector_GBps / agg.stream_GBps
    one = agg[(agg.threads == 1) & (agg['mode'] == 'stream')][['ds', 'k', 'graph', 'config', 'qps']].rename(columns={'qps': 'qps_1t'})
    agg = agg.merge(one, on=['ds', 'k', 'graph', 'config'], how='left')
    agg['scaling_efficiency'] = agg.qps / (agg.qps_1t * agg.threads)
    agg.to_csv(f'{out}/stream.csv', index=False)

    rows = []
    for key, d in agg.groupby(['ds', 'k', 'graph', 'threads', 'mode', 'batch'], dropna=False):
        fw = d[d.family == 'fixed_width']
        for _, m in d[d.family != 'fixed_width'].iterrows():
            q = interp_at(m.recall, fw.recall, fw.qps)
            p99 = interp_at(m.recall, fw.recall, fw.lat_p99_us, False)
            p50 = interp_at(m.recall, fw.recall, fw.lat_p50_us, False)
            ndis = interp_at(m.recall, fw.recall, fw.ndis_mean, False)
            bwm = interp_at(m.recall, fw.recall, fw.batch_wall_mean_ms, False) if fw.batch_wall_mean_ms.notna().all() else np.nan
            rows.append({**dict(zip(['ds', 'k', 'graph', 'threads', 'mode', 'batch'], key)), 'rule': m.family, 'target': m.target,
                         'L': m.L, 'recall': m.recall, 'qps': m.qps, 'fw_qps_at_recall': q, 'speedup_equal_recall': m.qps / q,
                         'work_vs_fw_equal_recall': m.ndis_mean / ndis, 'p50_us': m.lat_p50_us, 'fw_p50_us_at_recall': p50,
                         'p99_us': m.lat_p99_us, 'fw_p99_us_at_recall': p99, 'p99_ratio_fw_over_rule': p99 / m.lat_p99_us,
                         'batch_wall_ms': m.batch_wall_mean_ms, 'fw_batch_wall_ms_at_recall': bwm,
                         'batch_speedup_equal_recall': bwm / m.batch_wall_mean_ms if m.batch_wall_mean_ms == m.batch_wall_mean_ms else np.nan,
                         'fw_recall_range': f'{fw.recall.min():.4f}-{fw.recall.max():.4f}',
                         'vector_GBps': m.vector_GBps, 'stream_GBps': m.stream_GBps})
    E = pd.DataFrame(rows)
    E.to_csv(f'{out}/equal_recall.csv', index=False)
    return agg, E


def plots(agg, E, out, threads_list):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = '#1f2328', '#59636e', '#e6e8eb'
    COL = {'hnsw': '#2f6fb3', 'vamana': '#c4532d', 'nsg': '#2e8b57'}
    st = E[E['mode'] == 'stream']
    for ds, d in st.groupby('ds'):
        ks = sorted(d.k.unique())
        fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 3.6), dpi=150, squeeze=False, sharey=True)
        for ax, k in zip(axes[0], ks):
            for (g, rule, tgt), e in d[d.k == k].groupby(['graph', 'rule', 'target']):
                e = e.sort_values('threads')
                ax.plot(e.threads, e.speedup_equal_recall, color=COL[g], marker='o' if rule == 'mlp_wide' else 's', ms=3.5,
                        ls='-' if tgt == 0.99 else ':', lw=1.4, label=f'{g}, {"wide" if rule == "mlp_wide" else "hybrid"}, {tgt}')
            ax.axhline(1, color=MUTED, lw=1, zorder=0)
            ax.set_xscale('log', base=2); ax.set_xticks(threads_list); ax.set_xticklabels(threads_list)
            ax.grid(color=GRID, lw=0.6); ax.set_title(f'k = {k}', color=INK, fontsize=10)
            ax.set_xlabel('threads (queries in parallel)')
        axes[0, 0].set_ylabel('QPS speedup over fixed width\nat equal recall')
        h, l = axes[0, -1].get_legend_handles_labels()
        fig.legend(h, l, loc='upper center', ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.1))
        fig.suptitle(f'{ds.upper()}: learned stopping vs fixed width under multi-threaded search', x=0.01, ha='left', y=1.16,
                     color=INK, fontsize=10)
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(f'{out}/speedup_vs_threads_{ds}.{ext}', bbox_inches='tight')
        plt.close(fig)
    # QPS scaling and bandwidth for fixed width (all widths) on each dataset
    s = agg[(agg['mode'] == 'stream') & (agg.family == 'fixed_width')]
    if len(s):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
        for (ds, k, g), e in s.groupby(['ds', 'k', 'graph']):
            e = e.groupby('threads').agg(eff=('scaling_efficiency', 'median'), frac=('frac_of_stream', 'median')).reset_index()
            axes[0].plot(e.threads, e.eff, color=COL[g], lw=1, alpha=0.8, marker='o', ms=2.5, label=f'{ds} k={k} {g}')
            axes[1].plot(e.threads, e.frac, color=COL[g], lw=1, alpha=0.8, marker='o', ms=2.5)
        for ax in axes:
            ax.set_xscale('log', base=2); ax.set_xticks(threads_list); ax.set_xticklabels(threads_list); ax.grid(color=GRID, lw=0.6)
            ax.set_xlabel('threads')
        axes[0].set_ylabel('QPS / (threads x 1-thread QPS)'); axes[0].set_title('fixed width: parallel efficiency', fontsize=10)
        axes[1].set_ylabel('base-vector bytes read / STREAM triad'); axes[1].set_title('fixed width: share of memory bandwidth', fontsize=10)
        axes[0].legend(fontsize=5.5, frameon=False, ncol=2)
        fig.tight_layout()
        for ext in ['png', 'pdf']:
            fig.savefig(f'{out}/scaling_fixed_width.{ext}', bbox_inches='tight')
        plt.close(fig)


# ------------------------------------------------------------------------------------------------ smoke data
def write_toy_mlp(path, seed):
    """A valid mlp.bin (same format as week 4) with random weights, biased so that it stops at a sane point."""
    r = np.random.default_rng(seed)
    with open(path, 'wb') as f:
        f.write(b'MLPS'); np.array([1, 24, 32, 16, 2], np.int32).tofile(f)
        tr = np.zeros(24, np.int32); tr[[0, 1, 2, 3, 13]] = 1; tr.tofile(f)
        np.zeros(24, np.float32).tofile(f); np.full(24, 0.5, np.float32).tofile(f)
        for shape in [(32, 24), (32,), (16, 32), (16,), (2, 16), (2,)]:
            (r.normal(0, 0.3, shape) if len(shape) == 2 else np.zeros(shape)).astype(np.float32).tofile(f)
        np.array([128, 512], np.float32).tofile(f)


def make_smoke(root, n=20000, d=32, nq=400, deg=12):
    r = np.random.default_rng(0)
    centers = r.normal(0, 4, (40, d)).astype(np.float32)
    X = (centers[r.integers(0, 40, n)] + r.normal(0, 1, (n, d))).astype(np.float32)
    Q = (centers[r.integers(0, 40, nq)] + r.normal(0, 1, (nq, d))).astype(np.float32)
    for p in ['data/toy', 'gt/toy', 'indexes/week3_csr', f'results/{W5_DIR["toy"]}']:
        os.makedirs(f'{root}/{p}', exist_ok=True)
    np.save(f'{root}/data/toy/base.npy', X); np.save(f'{root}/data/toy/query.npy', Q)
    sq = (X ** 2).sum(1)
    def knn(A, kk):
        out = np.empty((len(A), kk), np.int32)
        for s in range(0, len(A), 1000):
            D = (A[s:s + 1000] ** 2).sum(1)[:, None] - 2 * A[s:s + 1000] @ X.T + sq[None]
            out[s:s + 1000] = np.argsort(D, 1)[:, :kk]
        return out
    np.save(f'{root}/gt/toy/test_I.npy', knn(Q, 100))
    nb = knn(X, deg + 1)[:, 1:]
    rnd = r.integers(0, n, (n, 4)).astype(np.int32)                 # a few random long links keep it connected
    nbr = np.concatenate([nb, rnd], 1)
    for g in GRAPHS:
        np.savez(f'{root}/indexes/week3_csr/toy_{g}.npz', offsets=np.arange(0, n * nbr.shape[1] + 1, nbr.shape[1], dtype=np.int64),
                 neighbors=nbr.reshape(-1), entry=np.int64(0))
    rows = []
    for k in [10, 100]:
        for g in GRAPHS:
            mp = f'{root}/models/toy/k{k}/mlp_distilled/pooled'; os.makedirs(mp, exist_ok=True)
            write_toy_mlp(f'{mp}/mlp.bin', k)
            for t, tau, L in [(0.95, 1e-3, 128), (0.99, 1e-4, 256)]:
                for role, LL in [('distilled MLP, lean wide beam', 2048), ('distilled MLP, hybrid', L)]:
                    rows.append({'ds': 'toy', 'k': k, 'graph': g, 'target': t, 'method': 'mlp_distilled', 'train': 'pooled', 'role': role,
                                 'param': tau, 'L': LL, 'recall': np.nan, 'latency_us_mean': np.nan})
    pd.DataFrame(rows).to_csv(f'{root}/results/{W5_DIR["toy"]}/lean_latency_summary.csv', index=False)
    CAP['toy'] = 8192


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.expanduser('~/ann_project'))
    ap.add_argument('--ds', default='gist,dbpedia,sift', help='datasets in run order; ones without inputs are skipped')
    ap.add_argument('--threads', default='1,4,8,16,30')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--min-seconds', type=float, default=2.0, help='wall time per measurement (rounds over the queries)')
    ap.add_argument('--out', default=None, help='default: <repo>/results/throughput (smoke: <root>/results/throughput)')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--reanalyse', default=None, help='results dir of a finished run: recompute tables and figures only')
    a = ap.parse_args()
    root = os.path.abspath(os.path.expanduser(a.root))
    if a.reanalyse:
        d = a.reanalyse
        R, P, bw = pd.read_csv(f'{d}/runs.csv.gz'), pd.read_csv(f'{d}/pilot.csv'), pd.read_csv(f'{d}/stream_triad.csv')
        agg, E = analyse(R, P, bw, d)
        plots(agg, E, d, sorted(R.threads.unique()))
        return
    if a.smoke:
        make_smoke(root); a.ds = 'toy'
    out = a.out or (f'{root}/results/throughput' if a.smoke else f'{REPO}/results/throughput')
    cache = f'{root}/cache/throughput'
    for d in [out, cache]:
        os.makedirs(d, exist_ok=True)
    ncpu = os.cpu_count()
    threads = [t for t in (int(x) for x in a.threads.split(',')) if t <= ncpu]
    if len(threads) < len(a.threads.split(',')):
        print(f'only {ncpu} CPUs: threads {threads}')
    tmax = max(threads)
    gb, tag = build_module(root)
    t_start = time.time()

    # memory bandwidth per thread count (first, on the idle box)
    bw_path = f'{cache}/stream_triad.csv'
    if os.path.exists(bw_path):
        bw = pd.read_csv(bw_path)
    else:
        n = (1 << 22) if a.smoke else (1 << 26)                    # 3 x 512 MB on the real run
        bw = pd.DataFrame([{'threads': t, 'GBps': gb.stream_triad(t, n, 5)} for t in threads])
        bw.to_csv(bw_path, index=False)
    print(bw.round(1).to_string(index=False), flush=True)

    rng = np.random.default_rng(2026)
    parts, pilots, inputs = [], [], {}
    for ds in a.ds.split(','):
        S, spath = summary_table(root, ds)
        need = [f'{root}/data/{ds}/base.npy', f'{root}/data/{ds}/query.npy', f'{root}/gt/{ds}/test_I.npy']
        if S is None or not all(os.path.exists(p) for p in need):
            print(f'== {ds}: inputs missing ({"no week-5 table" if S is None else [p for p in need if not os.path.exists(p)]}), skipped')
            continue
        inputs[ds] = spath
        cap = cap_for(root, ds)
        base = Q = gt = None
        for k in sorted(S[S.ds == ds].k.unique()):
            for g in GRAPHS:
                part, ppart = f'{cache}/{ds}_k{k}_{g}.csv', f'{cache}/{ds}_k{k}_{g}_pilot.csv'
                if os.path.exists(part):
                    parts.append(pd.read_csv(part)); pilots.append(pd.read_csv(ppart)); continue
                if not os.path.exists(f'{root}/indexes/week3_csr/{ds}_{g}.npz'):
                    print(f'== {ds} k={k} {g}: no graph, skipped'); continue
                learned = learned_configs(S, root, ds, k, g)
                if not learned:
                    continue
                if base is None:
                    t = time.time()
                    base = np.ascontiguousarray(np.load(f'{root}/data/{ds}/base.npy'), dtype=np.float32)
                    Q = np.ascontiguousarray(np.load(f'{root}/data/{ds}/query.npy'), dtype=np.float32)
                    gt = np.load(f'{root}/gt/{ds}/test_I.npy')
                    print(f'== {ds}: base {base.shape}, {len(Q)} queries, loaded in {time.time() - t:.0f}s', flush=True)
                t = time.time()
                G = load_graph(gb, root, ds, g, base)
                grid = [fw_config(L) for L in L_GRID if L >= k]
                P, nd = pilot(gb, G, Q, gt, k, cap, grid + learned, tmax)            # also warms the graph into memory
                widths = pick_widths(P, P[P.family != 'fixed_width'])
                cfgs = [c for c in grid if c['L'] in widths] + learned
                cost = dict(zip(P.config, P.cpu_us_per_query))
                print(f'== {ds} k={k} {g}: pilot {time.time() - t:.0f}s, fixed widths {widths}', flush=True)
                print(P[P.config.isin([c['config'] for c in cfgs])][['config', 'recall', 'ndis_mean', 'cpu_us_per_query']]
                      .round(4).to_string(index=False), flush=True)
                meta = {'ds': ds, 'k': int(k), 'graph': g}
                rows = []
                for T in threads:
                    t = time.time()
                    modes = [('stream', 0)] + ([('batch', T), ('batch', 8 * T)] if T == tmax else [])
                    rows += time_block(gb, G, Q, k, cap, cfgs, nd, T, modes, a.repeats, a.min_seconds, cost, rng, meta)
                    print(f'   threads {T}: {time.time() - t:.0f}s, load {os.getloadavg()[0]:.1f}', flush=True)
                df = pd.DataFrame(rows); df.to_csv(part, index=False)
                P = P.assign(ds=ds, k=int(k), graph=g, dim=base.shape[1]); P.to_csv(ppart, index=False)
                parts.append(df); pilots.append(P)
                del G
        del base, Q
    if not parts:
        print('nothing timed'); return
    R, P = pd.concat(parts, ignore_index=True), pd.concat(pilots, ignore_index=True)
    R.to_csv(f'{out}/runs.csv.gz', index=False); P.to_csv(f'{out}/pilot.csv', index=False); bw.to_csv(f'{out}/stream_triad.csv', index=False)
    agg, E = analyse(R, P, bw, out)
    plots(agg, E, out, threads)
    lscpu = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
    rec = {'smoke': a.smoke, 'threads': threads, 'repeats': a.repeats, 'min_seconds': a.min_seconds, 'module_tag': tag,
           'cpu_count': ncpu, 'lscpu': lscpu, 'platform': platform.platform(), 'inputs': inputs,
           'omp_env': {k: v for k, v in os.environ.items() if k.startswith('OMP_')},
           'minutes': round((time.time() - t_start) / 60, 1), 'date': time.strftime('%Y-%m-%d %H:%M %Z')}
    json.dump(rec, open(f'{out}/run_record.json', 'w'), indent=1)
    cols = ['ds', 'k', 'graph', 'rule', 'target', 'threads', 'recall', 'qps', 'speedup_equal_recall', 'work_vs_fw_equal_recall',
            'p99_ratio_fw_over_rule']
    print(E[E['mode'] == 'stream'][cols].round(3).to_string(index=False))
    b = E[E['mode'] == 'batch']
    if len(b):
        print(b[['ds', 'k', 'graph', 'rule', 'target', 'threads', 'batch', 'speedup_equal_recall', 'batch_speedup_equal_recall']]
              .round(3).to_string(index=False))
    print(f'done in {rec["minutes"]} min; outputs in {out}')


if __name__ == '__main__':
    main()
