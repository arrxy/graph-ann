"""Local tests for the week-3 traversal on a small synthetic dataset and all three graph types.

Run:  python tests/test_gtrace.py  [--bins DIR]   (DIR holds build_memory_index, test_nndescent, test_nsg_index)

Checks
  1. graph readers (Vamana, NSG, HNSW) produce valid CSR graphs; builders run
  2. the C++ traversal matches a pure-Python reference implementation: expansion order, ndis, discovery
     times and all 24 checkpoint features (k = 1, 10, 100)
  3. replay: a fixed-width search with width L ends exactly where the wide trace's prefix says it does,
     with the same recall (budget crossing equivalence)
  4. checkpoint n_hit equals recall recomputed from discovery times; feature causality (features at a
     checkpoint do not change when the search is allowed to run longer)
  5. labels: frontier exhaustion holds the final recall, cap-censored horizons are masked
  6. HNSW shared traversal vs native Faiss search at the same efSearch
"""
import argparse
import heapq
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import graph_io as gio  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--bins', default='/tmp/ext/bins')
ap.add_argument('--n', type=int, default=30000)
args = ap.parse_args()

rng = np.random.default_rng(7)
N, DIM, NQ = args.n, 24, 300
centers = rng.normal(size=(60, DIM)).astype(np.float32) * 1.5
base = (centers[rng.integers(0, 60, N)] + rng.normal(size=(N, DIM))).astype(np.float32)
base[100] = base[200]                      # an exact duplicate pair, to exercise id tie-breaks
Q = (centers[rng.integers(0, 60, NQ)] + rng.normal(size=(NQ, DIM))).astype(np.float32)
Q[0] = base[5]                              # a query that is exactly a base point (d_k can be 0 at k=1)


def exact_gt(base, Q, k=100):
    d = ((Q[:, None, :].astype(np.float64) - base[None].astype(np.float64)) ** 2).sum(-1)
    out = np.empty((len(Q), k), np.int32)
    for i in range(len(Q)):
        o = np.lexsort((np.arange(len(base)), d[i]))[:k]
        out[i] = o
    return out


GT = exact_gt(base, Q)
work = tempfile.mkdtemp(prefix='w3test_')
gt = gio.compile_gtrace(os.path.join(HERE, '..', 'src', 'gtrace.cpp'), os.path.join(work, 'gtrace'))
print('work dir', work)

# ------------------------------------------------------------------------------------------- build graphs
graphs = {}
import faiss  # noqa: E402
hn = faiss.IndexHNSWFlat(DIM, 8)
hn.hnsw.efConstruction = 100
hn.add(base)
off, nbr, upper = gio.hnsw_arrays(hn)
g = gt.Graph(base, off, nbr, upper['entry_point'])
g.set_hnsw_upper(**upper)
graphs['hnsw'] = (g, off, nbr, upper)

fbin, fvecs = f'{work}/base.fbin', f'{work}/base.fvecs'
gio.write_fbin(fbin, base)
gio.write_fvecs(fvecs, base)
x = np.fromfile(fvecs, dtype=np.float32).reshape(N, DIM + 1)
assert (x[:, 0].view(np.int32) == DIM).all() and np.array_equal(x[:, 1:], base)

secs = gio.build_vamana(args.bins, fbin, f'{work}/vamana', R=32, L=50, alpha=1.2, threads=4)
off, nbr, ep, meta = gio.load_diskann_graph(f'{work}/vamana', N)
graphs['vamana'] = (gt.Graph(base, off, nbr, ep), off, nbr, None)
print(f'vamana built in {secs:.1f}s', meta, gio.degree_stats(off), 'reach', gio.reachable_fraction(off, nbr, ep, N))

secs = gio.build_nsg(args.bins, args.bins, fvecs, f'{work}/knn.graph', f'{work}/nsg.graph',
                     K=50, L_knn=60, iters=8, S=10, R_knn=60, L=40, R=32, C=200, log_dir=work)
off, nbr, ep, meta = gio.load_nsg_graph(f'{work}/nsg.graph', N)
graphs['nsg'] = (gt.Graph(base, off, nbr, ep), off, nbr, None)
print('nsg built', secs, meta, gio.degree_stats(off), 'reach', gio.reachable_fraction(off, nbr, ep, N))
for name, (g, off, nbr, _) in graphs.items():
    assert off[-1] == len(nbr) and nbr.min() >= 0 and nbr.max() < N, name


# ------------------------------------------------------------------------------- python reference search
def ref_trace(off, nbr, entry, upper, q, gt_ids, L, cap, ks, stride=128):
    d2 = lambda i: float(np.sum((base[i].astype(np.float32) - q) ** 2, dtype=np.float32))  # noqa: E731
    dist = lambda i: gio_l2(q, base[i])  # noqa: E731
    ndis = 0
    if upper is not None:
        cur = upper['entry_point']; dc = dist(cur)
        for level in range(upper['max_level'], 0, -1):
            while True:
                prev = cur
                b = upper['offsets'][cur] + upper['cum_nneighbor_per_level'][level]
                e = upper['offsets'][cur] + upper['cum_nneighbor_per_level'][level + 1]
                for v in upper['neighbors'][b:e]:
                    if v < 0: break
                    dv = dist(v)
                    if (dv, v) < (dc, cur): cur, dc = int(v), dv
                if cur == prev: break
        ep, dep = cur, dc
    else:
        ep, dep = entry, dist(entry); ndis = 1
    rank = {int(v): r for r, v in enumerate(gt_ids)}
    disc = [-1] * len(gt_ids)
    evaluated = []   # (d, id)
    kst = {k: dict(last=0, ins=0, nxt=stride, hist=[], F=[], hit=[], nd=[]) for k in ks}

    def ev(v, dv):
        r = rank.get(int(v), -1)
        if r >= 0 and disc[r] < 0: disc[r] = ndis
        evaluated.append((dv, int(v)))
        srt = sorted(evaluated)
        p = srt.index((dv, int(v)))
        for k in ks:
            if p < k: kst[k]['ins'] += 1; kst[k]['last'] = ndis

    visited = {ep}
    ev(ep, dep)
    cand = [(dep, ep)]
    res = [(dep, ep)]   # sorted list, top-L
    order = []
    while cand:
        c = min(cand)
        if len(res) >= L and c > res[L - 1]: break
        if ndis >= cap: break
        cand.remove(c); order.append(c[1])
        for v in nbr[off[c[1]]:off[c[1] + 1]]:
            v = int(v)
            if v in visited: continue
            visited.add(v)
            dv = dist(v); ndis += 1
            ev(v, dv)
            if len(res) < L or (dv, v) < res[-1]:
                cand.append((dv, v)); res.append((dv, v)); res.sort(); res = res[:L]
        hops = len(order)
        for k in ks:
            s = kst[k]
            if ndis < s['nxt'] or s['nxt'] > cap: continue
            top = sorted(evaluated)[:k]
            nres = len(top); dk = top[-1][0]
            eps = np.float32(1e-6) * np.float32(dep) + np.float32(1e-20)
            den = np.float32(dk) + eps
            rk = lambda r: top[min(r, nres) - 1][0]  # noqa: E731
            front = [x for x in cand if not (len(res) >= L and x > res[L - 1])]
            fmin = min(front)[0] if front else 0.0
            F = [ndis, hops, len(front), ndis - s['last'], k, top[0][0] / den, rk((k + 3) // 4) / den,
                 rk((k + 1) // 2) / den, rk((3 * k + 3) // 4) / den, (fmin / den) if front else 0.0, dep / den,
                 dk, dep, s['ins'], ndis / max(hops, 1)]
            ids = set(v for _, v in top)
            H = s['hist']
            ch, to, mi = [], [], []
            for lag in (1, 2, 4):
                if len(H) >= lag:
                    dl, il = H[-lag]
                    ch.append(dk / dl - 1 if dl > 0 else 0.0); to.append(len(ids - il) / nres); mi.append(0)
                else:
                    ch.append(0.0); to.append(0.0); mi.append(1)
            s['F'].append(F + ch + to + mi)
            s['hit'].append(sum(1 for v in ids if rank.get(v, 999) < k))
            s['nd'].append(ndis)
            H.append((dk, ids))
            s['nxt'] = (ndis // stride + 1) * stride
    return dict(ndis=ndis, disc=disc, kst=kst, order=order)


def gio_l2(q, x):
    t = (q - x).astype(np.float32)
    return float(np.dot(t, t))


# ------------------------------------------------------------------------------------------------ tests
KS = [1, 10, 100]
fails = 0


def check(cond, msg):
    global fails
    if not cond:
        fails += 1
        print('FAIL', msg)


for name, (g, off, nbr, upper) in graphs.items():
    L, CAP = 256, 2048
    tr = gt.trace(g, Q, GT, L=L, cap=CAP, ks=KS, stride=128, nthreads=4)
    # (2) reference comparison on a handful of queries
    nfeat_bad = 0
    for qi in range(12):
        ref = ref_trace(off, nbr, g.entry, upper, Q[qi], GT[qi], L, CAP, KS)
        check(ref['ndis'] == tr['q_final_ndis'][qi], f'{name} q{qi} ndis {ref["ndis"]} vs {tr["q_final_ndis"][qi]}')
        check(list(ref['disc']) == list(tr['disc'][qi]), f'{name} q{qi} discovery times differ')
        for k in KS:
            pk = tr['per_k'][k]
            s, m = pk['q_start'][qi], pk['q_len'][qi]
            F = pk['feats'][s:s + m]
            R = np.array(ref['kst'][k]['F'], dtype=np.float64)
            check(len(R) == m, f'{name} q{qi} k{k} checkpoints {len(R)} vs {m}')
            if len(R) == m and m:
                ok = np.allclose(F, R, rtol=2e-4, atol=1e-5)
                if not ok:
                    bad = np.argwhere(~np.isclose(F, R, rtol=2e-4, atol=1e-5))
                    print(name, qi, k, 'feature mismatch at', bad[:5], F[tuple(bad[0])], R[tuple(bad[0])])
                    nfeat_bad += 1
                check(list(pk['n_hit'][s:s + m]) == ref['kst'][k]['hit'], f'{name} q{qi} k{k} n_hit')
                check(list(pk['ndis'][s:s + m]) == ref['kst'][k]['nd'], f'{name} q{qi} k{k} ckpt ndis')
    check(nfeat_bad == 0, f'{name}: {nfeat_bad} feature mismatches vs reference')

    # (4) n_hit == recall from discovery times at each checkpoint
    for k in KS:
        pk = tr['per_k'][k]
        r = gio.recall_at(tr['disc'][pk['qrow']], k, pk['ndis'])
        frac = np.mean(np.isclose(r * k, pk['n_hit']))
        check(frac > 0.999, f'{name} k{k}: n_hit vs discovery agree on only {frac:.4f}')
        check(np.all(np.diff(pk['ndis'])[np.diff(pk['qrow']) == 0] > 0), f'{name} k{k} checkpoints not increasing')
        check(np.all(pk['ckpt'] == pk['ndis'] // 128), f'{name} ckpt index')
        check(np.all(pk['n_res'] == np.minimum(k, pk['n_res'])), f'{name} n_res')

    # (4b) causality: running with a bigger cap does not change features at earlier checkpoints
    tr2 = gt.trace(g, Q, GT, L=L, cap=4096, ks=KS, nthreads=4)
    for k in KS:
        a, b = tr['per_k'][k], tr2['per_k'][k]
        sel = b['ckpt'] <= CAP // 128
        same = np.array_equal(a['feats'], b['feats'][sel]) if sel.sum() == len(a['feats']) else False
        check(same, f'{name} k{k}: features depend on the future (cap 2048 vs 4096)')

    # (3) replay: fixed width L ends where the wide trace's prefix says
    wide = gt.trace(g, Q, GT, L=1024, cap=10 ** 9, ks=[100], nthreads=4)
    for Lf in [16, 50, 100, 200]:
        for k in [1, 10, 100]:
            if Lf < k: continue
            fw = gt.fixed_width(g, Q, L=Lf, k=k, nthreads=4)
            rec_fw = np.array([len(np.intersect1d(fw['I'][i], GT[i, :k])) / k for i in range(NQ)])
            rec_pre = gio.recall_at(wide['disc'], k, fw['ndis'])
            check(np.mean(np.isclose(rec_fw, rec_pre)) > 0.995,
                  f'{name} replay L={Lf} k={k}: {np.mean(np.isclose(rec_fw, rec_pre)):.4f} agree')
            check(np.all(fw['ndis'] <= wide['q_final_ndis']), f'{name} replay ndis beyond wide trace')

    # (5) labels
    small = gt.trace(g, Q, GT, L=100, cap=10 ** 9, ks=[100], nthreads=4)  # small L: frontier exhausts
    check(np.all(small['q_end_reason'] == 0), f'{name} expected frontier exhaustion')
    capped = gt.trace(g, Q, GT, L=1024, cap=1024, ks=[100], nthreads=4)
    check(np.all(capped['q_end_reason'] == 1), f'{name} expected cap')
    for trx, ex in [(small, True), (capped, False)]:
        pk = trx['per_k'][100]
        sh = dict(pk, disc=trx['disc'], q_final_ndis=trx['q_final_ndis'], q_end_reason=trx['q_end_reason'])
        labels, r_t = gio.gain_labels(sh, 100)
        check(np.allclose(r_t * 100, pk['n_hit']), f'{name} r_t vs n_hit')
        for H, (y, mask) in labels.items():
            end = trx['q_final_ndis'][pk['qrow']]
            if ex:
                check(mask.all(), f'{name} exhausted traces must not be masked')
                fin = gio.recall_at(trx['disc'], 100, trx['q_final_ndis'])[pk['qrow']]
                past = pk['ndis'] + H >= end
                check(np.allclose((r_t + y)[past], fin[past]), f'{name} hold-final after exhaustion')
            else:
                check(np.array_equal(mask, pk['ndis'] + H <= end), f'{name} censor mask')
            check((y >= -1e-6).all() and (y <= 1 + 1e-6).all(), f'{name} gains out of [0,1]')
    print(f'[{name}] avg deg {g.avg_degree():.1f}  trace ok; mean final recall@100 (L=256,cap=2048) =',
          round(float(np.mean(tr['per_k'][100]['q_final_hit'] / 100)), 4))

# (6) HNSW shared vs native Faiss
g = graphs['hnsw'][0]
faiss.omp_set_num_threads(1)
for ef in [16, 64, 128, 256]:
    hn.hnsw.efSearch = ef
    st = faiss.cvar.hnsw_stats
    st.reset()
    Dn, In = hn.search(Q, 10)
    nd_native = st.ndis / NQ
    fw = gt.fixed_width(g, Q, L=ef, k=10, nthreads=1)
    r_n = np.mean([len(np.intersect1d(In[i], GT[i, :10])) / 10 for i in range(NQ)])
    r_s = np.mean([len(np.intersect1d(fw['I'][i], GT[i, :10])) / 10 for i in range(NQ)])
    nd_s = (fw['ndis'] + fw['upper_ndis']).mean()
    print(f'HNSW ef={ef}: recall@10 native {r_n:.4f} shared {r_s:.4f} | ndis native {nd_native:.0f} shared {nd_s:.0f}')
    check(abs(r_n - r_s) < 0.02, f'HNSW native vs shared recall ef={ef}')
    check(abs(nd_native - nd_s) / nd_native < 0.15, f'HNSW native vs shared ndis ef={ef}')

print('ALL TESTS PASSED' if fails == 0 else f'{fails} FAILURES')
sys.exit(1 if fails else 0)
