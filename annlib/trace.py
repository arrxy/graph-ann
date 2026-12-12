"""Instrumented graph traversal that logs search state every 128 base-layer distance evaluations.

Proposal section 4. The traversal is graph-agnostic: it takes a base-layer adjacency in CSR form plus an
entry routine, so the same code can later replay HNSW, Vamana and NSG. For HNSW the entry point is found by
Faiss-style greedy descent through the upper layers, exported from a Faiss `IndexHNSWFlat`.

Search policy traced: best-first expansion with an unbounded candidate queue and a top-K result heap (the
same loop as Li et al.'s learned-termination search), run up to a distance-evaluation cap or until the
frontier is exhausted. Stopping such a search at a checkpoint returns the top-k results found so far, which
is what an early-termination policy does, so one high-effort trace per query gives labels for every stopping
point.

A checkpoint is logged at the first completed expansion at or after each multiple of `CKPT` base-layer
evaluations, plus one final record when the search ends. Each record holds the raw state in `FIELDS`; the
24 model features of the proposal are derived from these records (and their lags) in training code.
"""
import numpy as np
import numba as nb

CKPT = 128
K_MAX = 100
FIELDS = [
    'ndis',            # base-layer distance evaluations so far
    'nexp',            # expansions (popped candidates) so far
    'frontier',        # candidates in the queue
    'last_change_1',   # ndis at the last change of the top-1 / top-10 / top-100 result set
    'last_change_10',
    'last_change_100',
    'd1', 'd10', 'd25', 'd50', 'd75', 'd100',   # result distances by rank (squared L2), inf if not filled
    'd_frontier_min',  # closest unexpanded candidate (inf if none)
    'd_entry',         # distance to the base-layer entry node
    'insertions_100',  # cumulative insertions into the top-100 heap
    'hit1',            # top-1 is at the exact nearest distance (tie-aware)
    'overlap10',       # |top-10 ∩ exact top-10|
    'overlap100',      # |top-100 ∩ exact top-100|
    'final',           # 1 for the end-of-search record
    'exhausted',       # 1 if the frontier emptied before the cap
    'upper_ndis',      # distance evaluations in the upper-layer descent
]
F = {name: i for i, name in enumerate(FIELDS)}
NF = len(FIELDS)


def export_hnsw(index):
    """Arrays describing a Faiss IndexHNSWFlat: vectors, per-level CSR neighbours, entry point."""
    import faiss
    h = index.hnsw
    return dict(
        X=faiss.rev_swig_ptr(faiss.downcast_index(index.storage).get_xb(), index.ntotal * index.d)
           .reshape(index.ntotal, index.d).copy(),
        neighbors=faiss.vector_to_array(h.neighbors).astype(np.int32),
        offsets=faiss.vector_to_array(h.offsets).astype(np.int64),
        cum=faiss.vector_to_array(h.cum_nneighbor_per_level).astype(np.int64),
        levels=faiss.vector_to_array(h.levels).astype(np.int32),
        entry=int(h.entry_point), max_level=int(h.max_level))


@nb.njit(inline='always')
def _l2(a, b):
    s = np.float32(0.0)
    for i in range(a.shape[0]):
        t = a[i] - b[i]
        s += t * t
    return s


# --- binary heaps on preallocated arrays -------------------------------------------------------------
@nb.njit(inline='always')
def _minheap_push(hd, hi, n, d, v):
    i = n
    while i > 0:
        p = (i - 1) >> 1
        if hd[p] <= d:
            break
        hd[i] = hd[p]; hi[i] = hi[p]; i = p
    hd[i] = d; hi[i] = v
    return n + 1


@nb.njit(inline='always')
def _minheap_pop(hd, hi, n):
    n -= 1
    d, v = hd[n], hi[n]
    i = 0
    while True:
        c = 2 * i + 1
        if c >= n:
            break
        if c + 1 < n and hd[c + 1] < hd[c]:
            c += 1
        if hd[c] >= d:
            break
        hd[i] = hd[c]; hi[i] = hi[c]; i = c
    hd[i] = d; hi[i] = v
    return n


@nb.njit(inline='always')
def _maxheap_replace_top(hd, hi, n, d, v):
    """Replace the max of a full max-heap of size n."""
    i = 0
    while True:
        c = 2 * i + 1
        if c >= n:
            break
        if c + 1 < n and hd[c + 1] > hd[c]:
            c += 1
        if hd[c] <= d:
            break
        hd[i] = hd[c]; hi[i] = hi[c]; i = c
    hd[i] = d; hi[i] = v


@nb.njit(inline='always')
def _maxheap_push(hd, hi, n, d, v):
    i = n
    while i > 0:
        p = (i - 1) >> 1
        if hd[p] >= d:
            break
        hd[i] = hd[p]; hi[i] = hi[p]; i = p
    hd[i] = d; hi[i] = v
    return n + 1


@nb.njit
def _record(out, row, ndis, nexp, nfront, lc1, lc10, lc100, rd, ri, nres, front_d, d_entry, ins,
            gt_d1, gt_I, final, exhausted, upper):
    o = np.argsort(rd[:nres])
    sd = rd[:nres][o]; si = ri[:nres][o]
    r = out[row]
    r[0] = ndis; r[1] = nexp; r[2] = nfront; r[3] = lc1; r[4] = lc10; r[5] = lc100
    for j, rank in enumerate((1, 10, 25, 50, 75, 100)):
        r[6 + j] = sd[rank - 1] if nres >= rank else np.inf
    r[12] = front_d; r[13] = d_entry; r[14] = ins
    r[15] = 1.0 if (nres > 0 and sd[0] <= gt_d1 * (1 + 1e-6)) else 0.0
    o10 = 0
    for a in range(min(10, nres)):
        for b in range(min(10, gt_I.shape[0])):
            if si[a] == gt_I[b]:
                o10 += 1; break
    gs = gt_I.copy(); gs.sort()
    o100 = 0
    for a in range(min(100, nres)):
        j = np.searchsorted(gs, si[a])
        if j < gs.shape[0] and gs[j] == si[a]:
            o100 += 1
    r[16] = o10; r[17] = o100; r[18] = final; r[19] = exhausted; r[20] = upper


@nb.njit
def trace_one(q, X, neighbors, offsets, cum, levels, entry, max_level, cap, gt_I, gt_d1, out, visited, stamp):
    """Trace one query. `visited` is an int32 array of size ntotal, `stamp` a value unique to this query.
    Returns the number of records written to `out` (shape [max_records, NF])."""
    # upper-layer greedy descent, as faiss greedy_update_nearest
    cur = entry
    dcur = _l2(q, X[cur])
    upper = 1
    for lvl in range(max_level, 0, -1):
        changed = True
        while changed:
            changed = False
            b = offsets[cur] + cum[lvl]; e = offsets[cur] + cum[lvl + 1]
            for j in range(b, e):
                v = neighbors[j]
                if v < 0:
                    break
                d = _l2(q, X[v]); upper += 1
                if d < dcur:
                    dcur = d; cur = v; changed = True
    d_entry = dcur
    # base layer: unbounded best-first with a top-K_MAX result heap
    cap_q = cap + 64
    cd = np.empty(cap_q, np.float32); ci = np.empty(cap_q, np.int32)
    rd = np.empty(K_MAX, np.float32); ri = np.empty(K_MAX, np.int32)
    nc = _minheap_push(cd, ci, 0, d_entry, cur)
    nres = _maxheap_push(rd, ri, 0, d_entry, cur)
    visited[cur] = stamp
    ndis = 0; nexp = 0; ins = 1
    lc1 = 0; lc10 = 0; lc100 = 0
    best = d_entry
    nrec = 0; next_ck = CKPT
    b0, b1 = cum[0], cum[1]
    while nc > 0 and ndis < cap:
        v0 = ci[0]
        nc = _minheap_pop(cd, ci, nc)
        nexp += 1
        base = offsets[v0]
        for j in range(base + b0, base + b1):
            v = neighbors[j]
            if v < 0:
                break
            if visited[v] == stamp:
                continue
            visited[v] = stamp
            d = _l2(q, X[v]); ndis += 1
            # 10th-best distance before insertion (for top-10 change tracking)
            if nres < K_MAX:
                nres = _maxheap_push(rd, ri, nres, d, v); ins += 1; lc100 = ndis
                inserted = True
            elif d < rd[0]:
                _maxheap_replace_top(rd, ri, nres, d, v); ins += 1; lc100 = ndis
                inserted = True
            else:
                inserted = False
            if inserted:
                if d < best:
                    best = d; lc1 = ndis
                # top-10 changes iff the new point ranks within the first 10
                rank = 0
                for a in range(nres):
                    if rd[a] < d:
                        rank += 1
                        if rank >= 10:
                            break
                if rank < 10:
                    lc10 = ndis
            if nc < cap_q:
                nc = _minheap_push(cd, ci, nc, d, v)
        if ndis >= next_ck and nrec < out.shape[0] - 1:
            _record(out, nrec, ndis, nexp, nc, lc1, lc10, lc100, rd, ri, nres, cd[0] if nc > 0 else np.inf,
                    d_entry, ins, gt_d1, gt_I, 0.0, 0.0, upper)
            nrec += 1
            while next_ck <= ndis:
                next_ck += CKPT
    _record(out, nrec, ndis, nexp, nc, lc1, lc10, lc100, rd, ri, nres, cd[0] if nc > 0 else np.inf,
            d_entry, ins, gt_d1, gt_I, 1.0, 1.0 if nc == 0 else 0.0, upper)
    return nrec + 1


@nb.njit(parallel=True)
def _trace_many(Q, X, neighbors, offsets, cum, levels, entry, max_level, cap, gt_I, gt_D, out, nrec):
    nq = Q.shape[0]
    nth = nb.get_num_threads()
    vis = np.zeros((nth, X.shape[0]), np.int32)
    chunk = (nq + nth - 1) // nth
    for t in nb.prange(nth):
        for i in range(t * chunk, min(nq, (t + 1) * chunk)):
            nrec[i] = trace_one(Q[i], X, neighbors, offsets, cum, levels, entry, max_level, cap,
                                gt_I[i], gt_D[i, 0], out[i], vis[t], i + 1)


def trace_queries(g, Q, gt_I, gt_D, cap=20000):
    """Trace every query. Returns (records [nq, max_records, NF] float32 with NaN padding, n_records [nq])."""
    max_rec = cap // CKPT + 3
    out = np.full((len(Q), max_rec, NF), np.nan, np.float32)
    nrec = np.zeros(len(Q), np.int32)
    _trace_many(np.ascontiguousarray(Q, np.float32), g['X'], g['neighbors'], g['offsets'], g['cum'], g['levels'],
                g['entry'], g['max_level'], cap, np.ascontiguousarray(gt_I[:, :K_MAX], np.int32),
                np.ascontiguousarray(gt_D, np.float32), out, nrec)
    return out, nrec


def records_frame(out, nrec, query_ids=None):
    """Flatten records into a DataFrame with one row per (query, checkpoint)."""
    import pandas as pd
    rows = np.concatenate([out[i, :nrec[i]] for i in range(len(nrec))])
    df = pd.DataFrame(rows, columns=FIELDS)
    q = np.repeat(np.arange(len(nrec)) if query_ids is None else np.asarray(query_ids), nrec)
    df.insert(0, 'query', q)
    df.insert(1, 'ckpt', np.concatenate([np.arange(n) for n in nrec]))
    return df
