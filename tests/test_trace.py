"""Checks annlib.trace against a slow pure-Python reference traversal on a small random HNSW graph.
Run: python tests/test_trace.py  (needs faiss-cpu, numba)."""
import sys, time, heapq, numpy as np, faiss
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from annlib.trace import export_hnsw, trace_queries, records_frame, FIELDS, CKPT, K_MAX
rng = np.random.default_rng(0)
xb = rng.standard_normal((20000, 32)).astype(np.float32); xq = rng.standard_normal((50, 32)).astype(np.float32)
idx = faiss.IndexHNSWFlat(32, 16); idx.hnsw.efConstruction = 100; idx.add(xb)
f = faiss.IndexFlatL2(32); f.add(xb); gD, gI = f.search(xq, 100)
g = export_hnsw(idx)
t = time.time(); out, nrec = trace_queries(g, xq, gI, gD, cap=3000); print('trace (incl. jit)', time.time() - t)
t = time.time(); out, nrec = trace_queries(g, xq, gI, gD, cap=3000); print('trace', time.time() - t)

def ref(q, gt_I, gt_d1, cap):
    X, nbr, off, cum = g['X'], g['neighbors'], g['offsets'], g['cum']
    d = lambda v: float(np.sum((q - X[v]).astype(np.float32) ** 2, dtype=np.float32))
    cur = g['entry']; dc = d(cur); up = 1
    for l in range(g['max_level'], 0, -1):
        ch = True
        while ch:
            ch = False
            for v in nbr[off[cur] + cum[l]: off[cur] + cum[l + 1]]:
                if v < 0: break
                dv = d(v); up += 1
                if dv < dc: dc, cur, ch = dv, v, True
    cand = [(dc, cur)]; res = [(dc, cur)]; vis = {cur}; ndis = nexp = 0; recs = []; nxt = CKPT
    def rec(final):
        s = sorted(res); ids = [i for _, i in s]
        return dict(ndis=ndis, nexp=nexp, frontier=len(cand), d1=s[0][0], hit1=float(s[0][0] <= gt_d1 * (1 + 1e-6)),
                    overlap10=len(set(ids[:10]) & set(gt_I[:10].tolist())), overlap100=len(set(ids) & set(gt_I.tolist())),
                    upper_ndis=up, final=final, d_entry=dc)
    while cand and ndis < cap:
        _, v0 = heapq.heappop(cand); nexp += 1
        for v in nbr[off[v0] + cum[0]: off[v0] + cum[1]]:
            if v < 0: break
            if v in vis: continue
            vis.add(v); dv = d(v); ndis += 1
            res.append((dv, v)); res = sorted(res)[:K_MAX]
            heapq.heappush(cand, (dv, v))
        if ndis >= nxt:
            recs.append(rec(0))
            while nxt <= ndis: nxt += CKPT
    recs.append(rec(1)); return recs

bad = 0
for i in range(10):
    r = ref(xq[i], gI[i], gD[i, 0], 3000)
    assert len(r) == nrec[i], (i, len(r), nrec[i])
    for j, rr in enumerate(r):
        for k, v in rr.items():
            a = out[i, j, FIELDS.index(k)]
            if not np.isclose(a, v, rtol=1e-5): bad += 1; print('mismatch', i, j, k, a, v)
print('reference mismatches:', bad)
df = records_frame(out, nrec)
print(df.groupby('ckpt')[['ndis', 'hit1', 'overlap10', 'overlap100']].mean().head(8))
fin = df[df.final == 1]; print('final hit1', fin.hit1.mean(), 'overlap100', fin.overlap100.mean())
# monotonicity: recall cannot drop along a trace
print('non-monotone hit1 steps:', int((df.groupby('query').hit1.diff() < 0).sum()), '| overlap100:', int((df.groupby('query').overlap100.diff() < 0).sum()))
