"""Builds the Yandex Text-to-Image (T2I-1M) artifacts in the same layout as the SIFT1M/GIST1M week-1 artifacts, so
that the week 3, 4 and 5 notebooks run on it unchanged with ANN_DS=t2i:

    ROOT/data/t2i/base.npy     1,000,000 x 201 float32: image embeddings, MIPS-to-L2 reduced (see Metric)
    ROOT/data/t2i/learn.npy       50,000 x 201 text queries for train / val / cal (official learn queries)
    ROOT/data/t2i/query.npy        1,000 x 201 text queries for test (official public queries)
    ROOT/data/t2i/meta.json        source, transform constant M, norm statistics, out-of-distribution check
    ROOT/splits/t2i_splits.json    split manifest (week-1 format; ids index learn.npy, test = 0..999)
    ROOT/gt/t2i/{train,val,cal,test}_{I,D}.npy   exact top-100 by inner product, float64 re-rank, ties by smaller id
    ROOT/indexes/t2i_exact_knn_K200.knng         exact 200-NN graph of the base (efanna format) for NSG

Source. Yandex Text-to-Image-1B (big-ann-benchmarks): 200-d Se-ResNeXt-101 image embeddings as the base, 200-d DSSM
text embeddings as queries, inner-product metric. The queries are a different modality from the base, which is the
point of this experiment. Base = the first 1M rows of base.1B.fbin (big-ann-benchmarks' own subsets are prefixes);
test = the first 1,000 public queries; train / val / cal = the first 50,000 learn queries. The three .fbin files are
read with HTTP range requests from storage.yandexcloud.net (~0.85 GB in all). If that host fails, the Hugging Face
copy unum-cloud/ann-t2i-1m (base.1M.fbin + query.public.100K.fbin) is used instead, with the learn pool taken from
public queries 1,000 to 50,999 (still real text queries, disjoint from the test queries).

Metric. Normalizing the T2I base vectors would change the neighbours (inner product, base norms vary), so the
problem is kept exactly and reduced to L2 (Bachrach et al. 2014): with M the largest base norm,
    base   x -> [x, sqrt(M^2 - |x|^2)] / M        query  q -> [q / |q|, 0]
Both sides are then unit vectors in 201-d and |q' - x'|^2 = 2 - 2 <q, x> / (|q| M), a decreasing function of <q, x>
for each query: L2 nearest neighbours, L2 graph builders and L2 search return exactly the inner-product neighbours,
with no pipeline change. Scaling a query does not change its inner-product ranking, so the query normalization is
exact too. Putting both sides on the unit sphere is the best-conditioned form of the reduction: with an unscaled
query, |q' - x'|^2 = |q|^2 + M^2 - 2 <q, x> carries a large constant, and float32 distances then lose the small
score gaps between neighbours (the smoke test's search and ground truth disagreed on the top-100 order). Base-to-base
distances in the reduced space (used to build the graphs) are the standard ones for this reduction.

Every step skips itself when its output exists. GPU (PyTorch) when present, else CPU.
Usage: python tools/prepare_t2i_data.py --root ~/ann_project
       python tools/prepare_t2i_data.py --root /tmp/x --synthetic 30000   (local smoke test, no download)
"""
import argparse, hashlib, json, os, struct, time, urllib.request
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.expanduser('~/ann_project'))
ap.add_argument('--n-base', type=int, default=1_000_000)
ap.add_argument('--n-test', type=int, default=1000)
ap.add_argument('--n-learn', type=int, default=50000, help='learn queries for train / val / cal')
ap.add_argument('--knn-k', type=int, default=200, help='exact kNN graph degree for NSG (0: skip)')
ap.add_argument('--source', default='auto', choices=['auto', 'yandex', 'hf'])
ap.add_argument('--download-only', action='store_true', help='fetch the raw vectors and stop (network only)')
ap.add_argument('--synthetic', type=int, default=0, help='smoke test: N synthetic base vectors with shifted queries')
args = ap.parse_args()
ROOT = os.path.abspath(args.root)
DS, DIM = 't2i', 200
RAW, DATA = f'{ROOT}/data/raw/{DS}', f'{ROOT}/data/{DS}'
for d in [RAW, DATA, f'{ROOT}/splits', f'{ROOT}/gt/{DS}', f'{ROOT}/indexes']:
    os.makedirs(d, exist_ok=True)
SIZES = {'train': 40000, 'val': 5000, 'cal': 5000}
if args.synthetic:
    args.n_base = args.synthetic
    f = args.n_learn / 50000
    SIZES = {k: max(50, int(v * f)) for k, v in SIZES.items()}
    args.n_learn = sum(SIZES.values())
assert sum(SIZES.values()) <= args.n_learn
PARTS = ['base', 'learn', 'query']
YANDEX = 'https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I'
HF_REPO = 'unum-cloud/ann-t2i-1m'


def fetch_rows(url, n, out):
    """First n rows of a remote .fbin (header: uint32 rows, uint32 dim; then float32 rows) via one range request,
    written as a local .fbin with a corrected header. Resumes a partial download."""
    if os.path.exists(out):
        return out
    with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-7'}), timeout=60) as r:
        n_all, d = struct.unpack('<II', r.read(8))
    assert d == DIM and n_all >= n, (url, n_all, d)
    need = n * d * 4
    part = out + '.part'
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > need: os.remove(part); have = 0
    t = time.time()
    while have < need:
        req = urllib.request.Request(url, headers={'Range': f'bytes={8 + have}-{8 + need - 1}'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, 'ab') as f:
                assert r.status == 206, f'{url}: server ignored the range request (HTTP {r.status})'
                while True:
                    b = r.read(1 << 22)
                    if not b: break
                    f.write(b); have += len(b)
        except (OSError, urllib.error.URLError) as e:   # dropped connection: resume from what arrived
            print(f'  {os.path.basename(url)}: {e}; resuming at {have:,} bytes', flush=True); time.sleep(5)
    with open(out, 'wb') as f:
        f.write(struct.pack('<II', n, d))
        with open(part, 'rb') as p:
            while True:
                b = p.read(1 << 24)
                if not b: break
                f.write(b)
    os.remove(part)
    print(f'  {os.path.basename(url)}: {n:,} rows in {time.time() - t:.0f}s', flush=True)
    return out


def read_fbin(path, n=None, start=0):
    n_all, d = np.fromfile(path, dtype=np.uint32, count=2)
    n = int(n_all) - start if n is None else n
    assert start + n <= n_all, (path, start, n, n_all)
    return np.fromfile(path, dtype=np.float32, count=n * int(d), offset=8 + 4 * start * int(d)).reshape(n, int(d))


def download():
    """(base, learn, test) raw 200-d vectors and a source label."""
    if args.source in ('auto', 'yandex'):
        try:
            print('downloading from storage.yandexcloud.net (range requests, ~0.85 GB) ...', flush=True)
            b = fetch_rows(f'{YANDEX}/base.1B.fbin', args.n_base, f'{RAW}/base.{args.n_base}.fbin')
            q = fetch_rows(f'{YANDEX}/query.public.100K.fbin', args.n_test, f'{RAW}/query.public.{args.n_test}.fbin')
            l = fetch_rows(f'{YANDEX}/query.learn.50M.fbin', args.n_learn, f'{RAW}/query.learn.{args.n_learn}.fbin')
            return read_fbin(b), read_fbin(l), read_fbin(q), \
                {'source': YANDEX, 'base': f'base.1B.fbin rows 0..{args.n_base - 1}',
                 'test': f'query.public.100K.fbin rows 0..{args.n_test - 1}',
                 'learn': f'query.learn.50M.fbin rows 0..{args.n_learn - 1}'}
        except Exception as e:
            if args.source == 'yandex': raise
            print('Yandex download failed:', repr(e), '-> Hugging Face copy', flush=True)
    from huggingface_hub import hf_hub_download
    b = hf_hub_download(HF_REPO, 'base.1M.fbin', repo_type='dataset', local_dir=RAW)
    q = hf_hub_download(HF_REPO, 'query.public.100K.fbin', repo_type='dataset', local_dir=RAW)
    assert args.n_base <= 1_000_000
    return read_fbin(b, args.n_base), read_fbin(q, args.n_learn, args.n_test), read_fbin(q, args.n_test), \
        {'source': f'huggingface.co/datasets/{HF_REPO}', 'base': f'base.1M.fbin rows 0..{args.n_base - 1}',
         'test': f'query.public.100K.fbin rows 0..{args.n_test - 1}',
         'learn': f'query.public.100K.fbin rows {args.n_test}..{args.n_test + args.n_learn - 1}'}


def synthetic():
    """Small stand-in with the T2I structure: base on a 16-d latent manifold with varied norms, queries from a shifted
    and wider latent distribution plus off-manifold noise (a different distribution), inner-product metric."""
    r = np.random.default_rng(7)
    W = r.standard_normal((16, DIM)).astype(np.float32) / 4
    base = r.standard_normal((args.n_base, 16)).astype(np.float32) @ W
    base += 0.05 * r.standard_normal(base.shape).astype(np.float32)
    base *= r.uniform(0.6, 1.4, (args.n_base, 1)).astype(np.float32)
    shift = r.standard_normal(16).astype(np.float32)
    def q(n):
        z = 1.5 * r.standard_normal((n, 16)).astype(np.float32) + shift
        return z @ W + 0.3 * r.standard_normal((n, DIM)).astype(np.float32)
    return base, q(args.n_learn), q(args.n_test), {'source': 'synthetic'}


def norm_stats(n):
    return {s: float(v) for s, v in zip(['min', 'p1', 'median', 'mean', 'p99', 'max'],
                                        [n.min(), np.percentile(n, 1), np.median(n), n.mean(), np.percentile(n, 99), n.max()])}


# 1. vectors and the MIPS-to-L2 reduction
if args.download_only:
    if not args.synthetic and not all(os.path.exists(f'{DATA}/{p}.npy') for p in PARTS):
        download()
    print('downloaded to', RAW); raise SystemExit
if not all(os.path.exists(f'{DATA}/{p}.npy') for p in PARTS):
    base, learn, test, src = synthetic() if args.synthetic else download()
    print({'base': base.shape, 'learn': learn.shape, 'test': test.shape}, src['source'], flush=True)
    bn = np.linalg.norm(base.astype(np.float64), axis=1)
    qn = {s: np.linalg.norm(x.astype(np.float64), axis=1) for s, x in [('learn', learn), ('test', test)]}
    assert all((v > 0).all() for v in qn.values()), 'zero query'
    M = float(bn.max())
    print(f'base norms {norm_stats(bn)}\nquery norms {norm_stats(qn["test"])}\nM = {M:.6f}', flush=True)
    extra = np.sqrt(np.maximum(M * M - bn * bn, 0.0))
    B = np.empty((len(base), DIM + 1), np.float32); B[:, :DIM] = base / M; B[:, DIM] = extra / M
    np.save(f'{DATA}/base.npy', B); del B
    for s, x in [('learn', learn), ('query', test)]:
        Q = np.zeros((len(x), DIM + 1), np.float32)
        Q[:, :DIM] = x / qn['learn' if s == 'learn' else 'test'][:, None]
        np.save(f'{DATA}/{s}.npy', Q)
    json.dump({**src, 'modality': 'base: Se-ResNeXt-101 image embeddings; queries: DSSM text embeddings',
               'metric': 'inner product, reduced exactly to squared L2: x -> [x, sqrt(M^2-|x|^2)]/M, q -> [q/|q|, 0] '
                         '(both unit norm); |q\'-x\'|^2 = 2 - 2<q,x>/(|q| M)',
               'M': M, 'dim_raw': DIM, 'dim': DIM + 1, 'base_norms': norm_stats(bn),
               'learn_query_norms': norm_stats(qn['learn']), 'test_query_norms': norm_stats(qn['test'])},
              open(f'{DATA}/meta.json', 'w'), indent=1)
    del base, learn, test
D = {p: np.load(f'{DATA}/{p}.npy', mmap_mode='r') for p in PARTS}
print({p: D[p].shape for p in PARTS})

# 2. splits (week-1 format; learn queries equal to a test query or to an earlier kept query are dropped:
#    real search logs repeat popular queries)
spath = f'{ROOT}/splits/{DS}_splits.json'
def row_hashes(X, bs=50000):
    out = []
    for i in range(0, len(X), bs):
        blk = np.ascontiguousarray(X[i:i + bs]); out += [hashlib.sha1(r.tobytes()).hexdigest() for r in blk]
    return np.array(out)
if not os.path.exists(spath):
    learn, query = D['learn'], D['query']
    perm = np.random.Generator(np.random.PCG64(2026)).permutation(len(learn))
    splits, start = {}, 0
    for name, n in SIZES.items():
        splits[name] = perm[start:start + n]; start += n
    splits['reserve'] = perm[start:]
    lh, qh = row_hashes(learn), set(row_hashes(query))
    seen, report = set(qh), {}
    for name in ['train', 'val', 'cal', 'reserve']:
        ids = splits[name]
        keep = np.ones(len(ids), bool)
        for j, i in enumerate(ids):
            keep[j] = lh[i] not in seen; seen.add(lh[i])
        report[name] = {'before': int(len(ids)), 'dropped': int((~keep).sum())}
        splits[name] = ids[keep]
    splits['test'] = np.arange(len(query))
    json.dump({'seed': 2026, 'rng': 'numpy PCG64', 'dup_report': report,
               'counts': {k: int(len(v)) for k, v in splits.items()},
               'ids': {k: v.tolist() for k, v in splits.items()}}, open(spath, 'w'))
S = json.load(open(spath)); print('splits', S['counts'], S['dup_report'])

# 3. exact ground truth (top-128 candidates in float32, float64 re-rank, ties by smaller id: week 1)
K, KC = 100, 128
def split_queries(split):
    if split == 'test': return np.array(D['query'], dtype=np.float32)
    ids = np.asarray(S['ids'][split], dtype=np.int64); order = np.argsort(ids)
    Q = np.empty((len(ids), D['learn'].shape[1]), np.float32); Q[order] = D['learn'][ids[order]]; return Q
knn_path = f'{ROOT}/indexes/{DS}_exact_knn_K{args.knn_k}.knng'
todo = [s for s in ['train', 'val', 'cal', 'test'] if not os.path.exists(f'{ROOT}/gt/{DS}/{s}_I.npy')]
need_knn = args.knn_k > 0 and not os.path.exists(knn_path)
if todo or need_knn:
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False
    base = np.array(D['base'], dtype=np.float32)
    B = torch.from_numpy(base).to(dev); Bn = (B * B).sum(1)
    print('device', dev, '| base', base.shape, flush=True)
    bs_q = 2048 if dev == 'cuda' else 256
    for split in todo:
        t = time.time(); Q = split_queries(split)
        I_out = np.empty((len(Q), K), np.int32); D_out = np.empty((len(Q), K), np.float32)
        for s in range(0, len(Q), bs_q):
            q = torch.from_numpy(Q[s:s + bs_q]).to(dev)
            dist = q @ B.T; dist.mul_(-2).add_(Bn[None, :]).add_((q * q).sum(1, keepdim=True))
            cand = torch.topk(dist, KC, dim=1, largest=False).indices.cpu().numpy(); del dist
            diff = base[cand].astype(np.float64) - Q[s:s + bs_q, None, :].astype(np.float64)
            dd = np.einsum('qkd,qkd->qk', diff, diff)
            order = np.lexsort((cand, dd), axis=1)[:, :K]
            I_out[s:s + bs_q] = np.take_along_axis(cand, order, 1); D_out[s:s + bs_q] = np.take_along_axis(dd, order, 1)
        np.save(f'{ROOT}/gt/{DS}/{split}_I.npy', I_out); np.save(f'{ROOT}/gt/{DS}/{split}_D.npy', D_out)
        print(f'gt {split} {I_out.shape} in {time.time() - t:.0f}s', flush=True)
    if todo:
        json.dump({'k': K, 'candidates': KC, 'metric': 'squared L2 in the augmented space (= inner-product order), '
                   'float64 re-rank', 'tie_break': 'smaller base id first', 'row_order': 'split manifest order',
                   'made_by': 'tools/prepare_t2i_data.py'}, open(f'{ROOT}/gt/{DS}/meta.json', 'w'), indent=2)

    # 4. exact kNN graph of the base for NSG (efanna .knng: per row uint32 K, then K uint32 ids; self excluded)
    if need_knn:
        if dev == 'cuda': torch.cuda.empty_cache()
        t = time.time(); KK, n = args.knn_k, len(base); bs = 4096 if dev == 'cuda' else 512
        with open(knn_path + '.part', 'wb') as f:
            for s in range(0, n, bs):
                q = B[s:s + bs]
                dist = q @ B.T; dist.mul_(-2).add_(Bn[None, :]).add_(Bn[s:s + bs, None])
                dist[torch.arange(len(q), device=dev), torch.arange(s, s + len(q), device=dev)] = float('inf')
                nb = torch.topk(dist, KK, dim=1, largest=False).indices.to(torch.int32).cpu().numpy(); del dist
                rows = np.empty((len(nb), KK + 1), np.uint32); rows[:, 0] = KK; rows[:, 1:] = nb
                rows.tofile(f)
                if s // bs % 50 == 0: print(f'  knn {s:,}/{n:,} {time.time() - t:.0f}s', flush=True)
        os.rename(knn_path + '.part', knn_path)
        print(f'exact {KK}-NN graph in {time.time() - t:.0f}s -> {knn_path}', flush=True)
    del B

# 5. checks: the L2 ground truth equals the inner-product order on raw vectors, and how far the text queries sit
#    from the image base compared with base points from each other (out-of-distribution measure, both in the
#    augmented space: query-to-1st-NN distance over base-point-to-1st-NN distance)
mpath = f'{DATA}/meta.json'; meta = json.load(open(mpath))
if 'ood' not in meta:
    base = np.asarray(D['base'], np.float64)
    Q = np.asarray(D['query'][:50], np.float64); I = np.load(f'{ROOT}/gt/{DS}/test_I.npy')
    ip = Q[:, :DIM] @ base[:, :DIM].T                       # raw inner products (query scaled, order unchanged)
    top_ip = np.argsort(-ip, 1, kind='stable')[:, :10]
    agree = float(np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(I[:50, :10], top_ip)]))
    r = np.random.default_rng(0); smp = r.choice(len(base), min(2000, len(base)), replace=False)
    bb = (base * base).sum(1)
    d_bb = np.concatenate([np.partition(bb[None, :] - 2 * base[c] @ base.T + bb[c, None], 1, axis=1)[:, 1]
                           for c in np.array_split(smp, max(1, len(smp) // 100))])     # nearest other base point
    Dt = np.load(f'{ROOT}/gt/{DS}/test_D.npy')[:, 0]
    meta['ood'] = {'test_top10_agreement_with_raw_inner_product': agree,
                   'median_query_nn1_dist': float(np.median(Dt)), 'median_base_nn1_dist': float(np.median(d_bb)),
                   'ratio': float(np.median(Dt) / np.median(d_bb)),
                   'note': 'squared L2 in the augmented space; ratio >> 1 means queries lie off the base manifold'}
    json.dump(meta, open(mpath, 'w'), indent=1)
print('ood check', json.dumps(meta['ood']))
assert meta['ood']['test_top10_agreement_with_raw_inner_product'] > 0.99, 'L2 order differs from inner product'
print('done:', ROOT)
