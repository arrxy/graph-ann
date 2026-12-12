"""Week-3 helpers: graph file readers, builder wrappers, the gtrace compile step, labels and trace shards.

The notebook week3_graphs_traces.ipynb embeds this file; keep it importable on its own so later weeks can
`from graph_io import *` after copying it next to their notebook.
"""
import hashlib
import json
import os
import subprocess
import sys
import sysconfig
import time

import numpy as np


# ------------------------------------------------------------------------------------------------ files
def write_fbin(path, X):
    """DiskANN .bin/.fbin: uint32 n, uint32 d, then float32 rows."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    with open(path, 'wb') as f:
        np.array(X.shape, dtype=np.uint32).tofile(f)
        X.tofile(f)


def write_fvecs(path, X, chunk=100_000):
    """TexMex .fvecs (what efanna and NSG read): per row int32 d then d float32."""
    X = np.asarray(X)
    n, d = X.shape
    with open(path, 'wb') as f:
        for s in range(0, n, chunk):
            blk = np.ascontiguousarray(X[s:s + chunk], dtype=np.float32)
            out = np.empty((len(blk), d + 1), dtype=np.float32)
            out[:, 0] = np.array([d], dtype=np.int32).view(np.float32)[0]
            out[:, 1:] = blk
            out.tofile(f)


def _read_adjacency(buf, pos, n):
    """Parse n records of (uint32 cnt, cnt x uint32) starting at word `pos` of a uint32 buffer."""
    cnt = np.empty(n, dtype=np.int64)
    starts = np.empty(n, dtype=np.int64)
    p = pos
    for i in range(n):          # 1M iterations of cheap numpy scalar work: ~1 s
        c = int(buf[p])
        cnt[i] = c
        starts[i] = p + 1
        p += 1 + c
    off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(cnt, out=off[1:])
    idx = np.repeat(starts - off[:-1], cnt) + np.arange(off[-1])
    return off, buf[idx].astype(np.int32), p


def load_diskann_graph(path, n):
    """In-memory DiskANN/Vamana graph: uint64 file size, uint32 max degree, uint32 start, uint64 frozen pts,
    then per node uint32 count + neighbours."""
    raw = np.fromfile(path, dtype=np.uint32)
    max_degree, start = int(raw[2]), int(raw[3])
    frozen = int(raw[4]) | (int(raw[5]) << 32)
    off, nbr, _ = _read_adjacency(raw, 6, n + frozen)
    if frozen:
        raise ValueError('frozen points are not expected in a static build')
    return off, nbr, start, {'max_degree': max_degree, 'start': start}


def load_nsg_graph(path, n):
    """NSG: uint32 width, uint32 ep, then per node uint32 count + neighbours."""
    raw = np.fromfile(path, dtype=np.uint32)
    width, ep = int(raw[0]), int(raw[1])
    off, nbr, _ = _read_adjacency(raw, 2, n)
    return off, nbr, ep, {'width': width, 'ep': ep}


def hnsw_arrays(index):
    """Pull the Faiss IndexHNSW graph apart: base-layer CSR (padding removed) plus raw upper-layer arrays."""
    import faiss
    h = index.hnsw
    neighbors = faiss.vector_to_array(h.neighbors).astype(np.int32)
    offsets = faiss.vector_to_array(h.offsets).astype(np.int64)
    cum = faiss.vector_to_array(h.cum_nneighbor_per_level).astype(np.int32)
    levels = faiss.vector_to_array(h.levels).astype(np.int32)
    n = index.ntotal
    b0, b1 = cum[0], cum[1]
    blk = neighbors[offsets[:n, None] + np.arange(b0, b1)[None, :]]       # [n, 2M]
    valid = blk >= 0
    off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(valid.sum(1), out=off[1:])
    nbr = blk[valid].astype(np.int32)
    upper = dict(neighbors=neighbors, offsets=offsets, cum_nneighbor_per_level=cum, levels=levels,
                 entry_point=int(h.entry_point), max_level=int(h.max_level))
    return off, nbr, upper


def degree_stats(off):
    deg = np.diff(off)
    return {'avg_out_degree': float(deg.mean()), 'max_out_degree': int(deg.max()),
            'min_out_degree': int(deg.min()), 'zero_out_degree_nodes': int((deg == 0).sum())}


def reachable_fraction(off, nbr, entry, n):
    """Fraction of nodes reachable from the entry along out-edges (BFS)."""
    seen = np.zeros(n, dtype=bool)
    seen[entry] = True
    frontier = np.array([entry])
    while len(frontier):
        deg = off[frontier + 1] - off[frontier]
        idx = np.repeat(off[frontier] - np.concatenate([[0], np.cumsum(deg)[:-1]]), deg) + np.arange(deg.sum())
        nxt = np.unique(nbr[idx])
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return float(seen.mean())


# ------------------------------------------------------------------------------------------------ gtrace
def file_sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]


def compile_gtrace(src, out_dir, cache_dir=None):
    """Compile src/gtrace.cpp into a Python extension in out_dir (reusing a cached .so keyed by the source
    hash and Python version) and import it."""
    import pybind11
    os.makedirs(out_dir, exist_ok=True)
    ext = sysconfig.get_config_var('EXT_SUFFIX')
    tag = f'{file_sha(src)}_py{sys.version_info.major}{sys.version_info.minor}'
    so = os.path.join(out_dir, 'gtrace' + ext)
    stamp = os.path.join(out_dir, 'gtrace.tag')
    cached = os.path.join(cache_dir, f'gtrace_{tag}{ext}') if cache_dir else None
    if not (os.path.exists(so) and os.path.exists(stamp) and open(stamp).read() == tag):
        if cached and os.path.exists(cached):
            import shutil
            shutil.copy(cached, so)
        else:
            cmd = ['g++', '-O3', '-std=c++17', '-fvisibility=hidden', '-mavx2', '-mfma', '-fopenmp', '-shared', '-fPIC',
                   '-I' + pybind11.get_include(), '-I' + sysconfig.get_paths()['include'], src, '-o', so]
            t = time.time()
            subprocess.run(cmd, check=True)
            print(f'compiled gtrace in {time.time() - t:.0f}s')
            if cached:
                import shutil
                os.makedirs(cache_dir, exist_ok=True)
                shutil.copy(so, cached)
        open(stamp, 'w').write(tag)
    if out_dir not in sys.path:
        sys.path.insert(0, out_dir)
    import importlib
    import gtrace
    return importlib.reload(gtrace)


# ------------------------------------------------------------------------------------------------ labels
def recall_at(disc, k, t):
    """r_q(t) from exact discovery times: fraction of the exact top-k evaluated by base-layer work t.
    disc: [Q, >=k] int (-1 = never); t: [Q] or scalar."""
    d = disc[:, :k]
    t = np.broadcast_to(np.asarray(t), (len(d),))
    return ((d >= 0) & (d <= t[:, None])).sum(1) / k


def gain_labels(shard, k, horizons=(128, 512)):
    """y_H(q, t) = r(t+H) - r(t) per checkpoint from the exact discovery traces in a shard.
    After frontier exhaustion r is held at its final value; labels whose t+H passes a capped trace's end
    are masked (mask = False).  Returns {H: (y, mask)}."""
    disc = shard['disc'][:, :k]
    q = shard['qrow']
    t = shard['ndis'].astype(np.int64)
    end = shard['q_final_ndis'][q].astype(np.int64)
    capped = shard['q_end_reason'][q] == 1
    dq = disc[q]
    found = dq >= 0
    r_t = (found & (dq <= t[:, None])).sum(1) / k
    out = {}
    for H in horizons:
        th = np.minimum(t + H, end)                 # past termination the result set no longer changes
        r_h = (found & (dq <= th[:, None])).sum(1) / k
        mask = ~(capped & (t + H > end))
        out[H] = ((r_h - r_t).astype(np.float32), mask)
    return out, r_t.astype(np.float32)


# ------------------------------------------------------------------------------------------------ shards
def save_shard(path, tr, k, meta):
    """Write one (dataset, graph, k, split) shard in the agreed schema."""
    pk = tr['per_k'][k]
    arrays = dict(
        qrow=pk['qrow'], ckpt=pk['ckpt'], ndis=pk['ndis'], n_hit=pk['n_hit'], n_res=pk['n_res'],
        feats=pk['feats'], q_start=pk['q_start'], q_len=pk['q_len'], q_end_reason=tr['q_end_reason'],
        q_final_ndis=tr['q_final_ndis'], q_final_hit=pk['q_final_hit'], q_upper_ndis=tr['q_upper_ndis'],
        disc=np.ascontiguousarray(tr['disc'][:, :k]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    json.dump(meta, open(path[:-4] + '.json', 'w'), indent=2)


def concat_traces(parts):
    """Concatenate trace() outputs of consecutive query chunks."""
    out = {key: np.concatenate([p[key] for p in parts]) for key in
           ['q_end_reason', 'q_final_ndis', 'q_upper_ndis', 'disc']}
    out['per_k'] = {}
    for k in parts[0]['per_k']:
        ps = [p['per_k'][k] for p in parts]
        d = {}
        nq_seen, n_seen = 0, 0
        qrow, qstart = [], []
        for p in ps:
            qrow.append(p['qrow'] + nq_seen)
            qstart.append(p['q_start'] + n_seen)
            nq_seen += len(p['q_len'])
            n_seen += len(p['ndis'])
        d['qrow'] = np.concatenate(qrow)
        d['q_start'] = np.concatenate(qstart)
        for key in ['feats', 'ndis', 'ckpt', 'n_hit', 'n_res', 'q_len', 'q_final_hit']:
            d[key] = np.concatenate([p[key] for p in ps])
        out['per_k'][k] = d
    return out


# ------------------------------------------------------------------------------------------------ builders
def run_logged(cmd, log_path):
    """Run a builder binary, tee its output to a log file, raise with the log tail on failure."""
    t = time.time()
    with open(log_path, 'w') as log:
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    secs = time.time() - t
    if p.returncode != 0:
        raise RuntimeError(f'{cmd[0]} failed ({p.returncode}):\n' + open(log_path).read()[-3000:])
    return secs


def build_vamana(diskann_bin, fbin, prefix, R=64, L=125, alpha=1.2, threads=None, log=None):
    """In-memory Vamana with DiskANN's build_memory_index (full precision, L2)."""
    threads = threads or os.cpu_count()
    cmd = [f'{diskann_bin}/build_memory_index', '--data_type', 'float', '--dist_fn', 'l2',
           '--data_path', fbin, '--index_path_prefix', prefix, '-R', str(R), '-L', str(L),
           '--alpha', str(alpha), '-T', str(threads)]
    return run_logged(cmd, log or prefix + '.build.log')


def build_nsg(efanna_bin, nsg_bin, fvecs, knn_path, nsg_path, K=200, L_knn=200, iters=10, S=10, R_knn=100,
              L=40, R=50, C=500, log_dir=None):
    """Approximate kNN graph with efanna NN-Descent, then the NSG reference builder on top of it."""
    log_dir = log_dir or os.path.dirname(nsg_path)
    secs = {}
    if not os.path.exists(knn_path):
        secs['knn_seconds'] = run_logged([f'{efanna_bin}/test_nndescent', fvecs, knn_path, str(K), str(L_knn),
                                          str(iters), str(S), str(R_knn)], f'{log_dir}/efanna_knn.log')
    secs['nsg_seconds'] = run_logged([f'{nsg_bin}/test_nsg_index', fvecs, knn_path, str(L), str(R), str(C),
                                      nsg_path], f'{log_dir}/nsg_build.log')
    return secs
