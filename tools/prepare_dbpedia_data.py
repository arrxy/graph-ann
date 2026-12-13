"""Builds the DBpedia-OpenAI-1M artifacts in the same layout as the SIFT1M/GIST1M week-1 artifacts, so that the
week 3, 4 and 5 notebooks run on it unchanged with ANN_DS=dbpedia:

    ROOT/data/dbpedia/base.npy     949,000 x 1536 float32, unit L2 norm
    ROOT/data/dbpedia/learn.npy     50,000 held-out vectors: the train / val / cal query pool
    ROOT/data/dbpedia/query.npy      1,000 held-out vectors: the test queries
    ROOT/splits/dbpedia_splits.json  split manifest (same format as week 1; ids index learn.npy, test = 0..999)
    ROOT/gt/dbpedia/{train,val,cal,test}_{I,D}.npy   exact top-100, float64 re-rank, ties by smaller id
    ROOT/indexes/dbpedia_exact_knn_K200.knng         exact 200-NN graph of the base (efanna format) for NSG

Source: the 1M DBpedia entity embeddings from OpenAI text-embedding-ada-002 (1,536-d), Hugging Face dataset
KShivendu/dbpedia-entities-openai-1M (the source of ann-benchmarks' dbpedia-openai-1000k-angular). The dataset
ships no separate query set, so queries are held out from the 1M vectors with the week-1 seed (PCG64, 2026).

Metric. The vectors are angular (cosine). Every vector is normalized to unit length here, after which squared L2
distance is 2 - 2 cos, a monotone map of cosine distance: L2 nearest neighbours, L2 graph builders and L2 search
give exactly the cosine / inner-product neighbours, so no pipeline code needs a second metric.

NSG's kNN graph. NN-Descent on 1M x 1536 takes hours on CPU; the exact 200-NN graph takes minutes on a GPU, so it is
computed here (self excluded) and week 3 uses it instead of building one.

Every step skips itself when its output exists. GPU (PyTorch) when present, else CPU.
Usage: python tools/prepare_dbpedia_data.py --root ~/ann_project
       python tools/prepare_dbpedia_data.py --root /tmp/x --synthetic 30000   (local smoke test, no download)
"""
import argparse, glob, hashlib, json, os, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.expanduser('~/ann_project'))
ap.add_argument('--hf-repo', default='KShivendu/dbpedia-entities-openai-1M')
ap.add_argument('--n-test', type=int, default=1000)
ap.add_argument('--n-learn', type=int, default=50000, help='held-out pool for train / val / cal')
ap.add_argument('--knn-k', type=int, default=200, help='exact kNN graph degree for NSG (0: skip)')
ap.add_argument('--download-only', action='store_true', help='fetch the parquet files and stop (network only)')
ap.add_argument('--synthetic', type=int, default=0, help='smoke test: N random clustered 1536-d vectors, no download')
args = ap.parse_args()
ROOT = os.path.abspath(args.root)
DS = 'dbpedia'
RAW, DATA = f'{ROOT}/data/raw/{DS}', f'{ROOT}/data/{DS}'
for d in [RAW, DATA, f'{ROOT}/splits', f'{ROOT}/gt/{DS}', f'{ROOT}/indexes']:
    os.makedirs(d, exist_ok=True)
SIZES = {'train': 40000, 'val': 5000, 'cal': 5000}
if args.synthetic:   # keep the split proportions on a small set
    f = args.n_learn / 50000
    SIZES = {k: max(50, int(v * f)) for k, v in SIZES.items()}
    args.n_learn = sum(SIZES.values())
assert sum(SIZES.values()) <= args.n_learn
PARTS = ['base', 'learn', 'query']


def load_raw():
    """All vectors as float32 [N, 1536] in the dataset's row order."""
    if args.synthetic:
        r = np.random.default_rng(7)
        c = r.standard_normal((64, 1536)).astype(np.float32)
        X = c[r.integers(0, 64, args.synthetic)] + 0.6 * r.standard_normal((args.synthetic, 1536)).astype(np.float32)
        return X
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    print(f'downloading {args.hf_repo} parquet files (~6 GB) ...', flush=True)
    path = snapshot_download(args.hf_repo, repo_type='dataset', allow_patterns=['*.parquet'], local_dir=RAW,
                             max_workers=8)
    files = sorted(glob.glob(f'{path}/**/*.parquet', recursive=True))
    assert files, f'no parquet files under {path}'
    schema = pq.read_schema(files[0])
    col = next((n for n in ['openai', 'embedding', 'emb'] if n in schema.names), None)
    if col is None:   # any list<float> column
        col = next(f.name for f in schema if str(f.type).startswith(('list<', 'large_list<', 'fixed_size_list<')))
    print('files', len(files), '| embedding column', repr(col), flush=True)
    out = []
    for fn in files:
        t = pq.read_table(fn, columns=[col]).column(col).combine_chunks()
        flat = t.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
        out.append(flat.reshape(len(t), -1))
    X = np.concatenate(out)
    assert X.shape[1] == 1536, X.shape
    return X


# 1. vectors, normalization and held-out queries
if args.download_only:
    if not args.synthetic and not all(os.path.exists(f'{DATA}/{p}.npy') for p in PARTS):
        from huggingface_hub import snapshot_download
        snapshot_download(args.hf_repo, repo_type='dataset', allow_patterns=['*.parquet'], local_dir=RAW, max_workers=8)
    print('downloaded to', RAW); raise SystemExit
if not all(os.path.exists(f'{DATA}/{p}.npy') for p in PARTS):
    X = load_raw(); N0 = len(X)
    norms = np.linalg.norm(X.astype(np.float64), axis=1)
    print(f'{N0:,} vectors, dim {X.shape[1]}, norms min {norms.min():.4f} mean {norms.mean():.4f} max {norms.max():.4f}')
    assert (norms > 0).all(), 'zero vector'
    X = (X / norms[:, None]).astype(np.float32)
    perm = np.random.Generator(np.random.PCG64(2026)).permutation(N0)
    test_rows, learn_rows = perm[:args.n_test], perm[args.n_test:args.n_test + args.n_learn]
    base_rows = np.sort(perm[args.n_test + args.n_learn:])        # base keeps the dataset's order
    np.save(f'{DATA}/query.npy', X[test_rows]); np.save(f'{DATA}/learn.npy', X[learn_rows])
    np.save(f'{DATA}/base.npy', X[base_rows])
    json.dump({'source': 'synthetic' if args.synthetic else f'huggingface.co/datasets/{args.hf_repo}',
               'model': 'OpenAI text-embedding-ada-002', 'n_source': int(N0), 'normalized': 'unit L2 norm',
               'metric': 'squared L2 on unit vectors = 2 - 2 cos (cosine / inner-product order)',
               'holdout_seed': 2026, 'rng': 'numpy PCG64 permutation of source rows',
               'rows': {'query': test_rows.tolist(), 'learn': learn_rows.tolist()}},
              open(f'{DATA}/meta.json', 'w'))
    del X
D = {p: np.load(f'{DATA}/{p}.npy', mmap_mode='r') for p in PARTS}
print({p: D[p].shape for p in PARTS})

# 2. splits (week-1 format: ids index learn.npy; duplicates of the test queries or earlier splits dropped)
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
        for j, i in enumerate(ids):      # also drops repeats inside the split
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
    if split == 'test': return np.ascontiguousarray(D['query'], dtype=np.float32)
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
    for split in todo:
        t = time.time(); Q = split_queries(split)
        I_out = np.empty((len(Q), K), np.int32); D_out = np.empty((len(Q), K), np.float32)
        for s in range(0, len(Q), 1024):
            q = torch.from_numpy(Q[s:s + 1024]).to(dev)
            dist = q @ B.T; dist.mul_(-2).add_(Bn[None, :]).add_((q * q).sum(1, keepdim=True))   # in place
            cand = torch.topk(dist, KC, dim=1, largest=False).indices.cpu().numpy(); del dist
            diff = base[cand].astype(np.float64) - Q[s:s + 1024, None, :].astype(np.float64)
            dd = np.einsum('qkd,qkd->qk', diff, diff)
            order = np.lexsort((cand, dd), axis=1)[:, :K]
            I_out[s:s + 1024] = np.take_along_axis(cand, order, 1); D_out[s:s + 1024] = np.take_along_axis(dd, order, 1)
        np.save(f'{ROOT}/gt/{DS}/{split}_I.npy', I_out); np.save(f'{ROOT}/gt/{DS}/{split}_D.npy', D_out)
        print(f'gt {split} {I_out.shape} in {time.time() - t:.0f}s', flush=True)
    if todo:
        json.dump({'k': K, 'candidates': KC, 'metric': 'squared L2 on unit vectors (= 2 - 2 cos), float64 re-rank',
                   'tie_break': 'smaller base id first', 'row_order': 'split manifest order',
                   'made_by': 'tools/prepare_dbpedia_data.py'}, open(f'{ROOT}/gt/{DS}/meta.json', 'w'), indent=2)

    # 4. exact kNN graph of the base for NSG (efanna .knng: per row uint32 K, then K uint32 ids; self excluded)
    if need_knn:
        if dev == 'cuda': torch.cuda.empty_cache()
        # 1,024 rows: one 1024 x 949k float32 block (3.9 GB) next to the 5.8 GB base, built in place
        t = time.time(); KK, n = args.knn_k, len(base); bs = 1024 if dev == 'cuda' else 512
        with open(knn_path + '.part', 'wb') as f:
            for s in range(0, n, bs):
                q = B[s:s + bs]
                dist = q @ B.T; dist.mul_(-2).add_(Bn[None, :]).add_(Bn[s:s + bs, None])
                dist[torch.arange(len(q), device=dev), torch.arange(s, s + len(q), device=dev)] = float('inf')
                nb = torch.topk(dist, KK, dim=1, largest=False).indices.to(torch.int32).cpu().numpy(); del dist
                rows = np.empty((len(nb), KK + 1), np.uint32); rows[:, 0] = KK; rows[:, 1:] = nb
                rows.tofile(f)
                if s // bs % 100 == 0: print(f'  knn {s:,}/{n:,} {time.time() - t:.0f}s', flush=True)
        os.rename(knn_path + '.part', knn_path)
        print(f'exact {KK}-NN graph in {time.time() - t:.0f}s -> {knn_path}', flush=True)
    del B

# sanity: unit norms, and ground-truth order equals inner-product order on a few test queries
Q = np.asarray(D['query'][:20], np.float64); I = np.load(f'{ROOT}/gt/{DS}/test_I.npy')[:20]
ip = Q @ np.asarray(D['base'], np.float64).T
top_ip = np.argsort(-ip, 1, kind='stable')[:, :10]
print('norm check %.6f' % float(np.abs(np.linalg.norm(Q, axis=1) - 1).max()),
      '| top-10 agreement with inner product %.4f' % np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(I[:, :10], top_ip)]))
print('done:', ROOT)
