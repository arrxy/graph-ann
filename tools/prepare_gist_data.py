"""Recreates the GIST1M week-1 artifacts outside Colab (e.g. on a Lambda Cloud instance), byte-for-byte the same
recipe as graph_ann.ipynb, plus Li et al.'s HNSW index from week 2:

    ROOT/data/gist/{base,learn,query,groundtruth}.npy   texmex GIST1M
    ROOT/splits/gist_splits.json                        seed 2026 PCG64 permutation, duplicate check (week 1)
    ROOT/gt/gist/{train,val,cal,test}_{I,D}.npy         exact top-100, float64 re-rank, ties by smaller id
    ROOT/indexes/gist_hnsw_M16_efc500_lifork.faissindex authors' populated index (Google Drive id from week 1)
    ROOT/results/week2/                                  week-2 tables, copied from this repository

Every step skips itself when its output exists. Ground truth uses the GPU through PyTorch when one is present.
Usage: python tools/prepare_gist_data.py --root ~/ann_project
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.expanduser('~/ann_project'))
ap.add_argument('--skip-li-index', action='store_true', help='do not download the authors\' HNSW index (week 3 then builds one)')
args = ap.parse_args()
ROOT = os.path.abspath(args.root); REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW, DATA, TMP = f'{ROOT}/data/raw', f'{ROOT}/data/gist', f'{ROOT}/_local'
for d in [RAW, DATA, TMP, f'{ROOT}/splits', f'{ROOT}/gt/gist', f'{ROOT}/indexes']:
    os.makedirs(d, exist_ok=True)
PARTS = ['base', 'learn', 'query', 'groundtruth']

def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]; raw = raw.reshape(-1, d + 1)
    assert (raw[:, 0] == d).all(), f'bad file {path}'
    return raw[:, 1:].view(dtype).copy()

def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while b := f.read(chunk): h.update(b)
    return h.hexdigest()

# 1. data
if not all(os.path.exists(f'{DATA}/{p}.npy') for p in PARTS):
    tar = f'{RAW}/gist.tar.gz'
    if not os.path.exists(tar):
        print('downloading gist.tar.gz (2.6 GB) ...', flush=True)
        subprocess.run(['wget', '-q', '--show-progress', '--tries=10', '-O', tar + '.part',
                        'ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz'], check=True)
        os.rename(tar + '.part', tar)
    subprocess.run(['tar', '-xzf', tar, '-C', TMP], check=True)
    for p in PARTS:
        ext, dt = ('ivecs', np.int32) if p == 'groundtruth' else ('fvecs', np.float32)
        arr = read_vecs(f'{TMP}/gist/gist_{p}.{ext}', dt)
        np.save(f'{DATA}/{p}.npy', arr); print('saved', p, arr.shape, flush=True); del arr
    shutil.rmtree(f'{TMP}/gist')
D = {p: np.load(f'{DATA}/{p}.npy', mmap_mode='r') for p in PARTS}
print({p: D[p].shape for p in PARTS})

# 2. splits (same code and seed as week 1)
SIZES = {'train': 40000, 'val': 5000, 'cal': 5000}
spath = f'{ROOT}/splits/gist_splits.json'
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
        ids = splits[name]; keep = np.array([lh[i] not in seen for i in ids], dtype=bool)
        report[name] = {'before': int(len(ids)), 'dropped': int((~keep).sum())}
        splits[name] = ids[keep]; seen |= set(lh[splits[name]])
    splits['test'] = np.arange(len(query))
    json.dump({'seed': 2026, 'rng': 'numpy PCG64', 'dup_report': report,
               'counts': {k: int(len(v)) for k, v in splits.items()},
               'ids': {k: v.tolist() for k, v in splits.items()}}, open(spath, 'w'))
S = json.load(open(spath)); print('splits', S['counts'])

# 3. exact ground truth (top-128 candidates on GPU in float32, float64 re-rank, ties by smaller id: week 1)
K, KC = 100, 128
def split_queries(split):
    if split == 'test': return np.ascontiguousarray(D['query'], dtype=np.float32)
    ids = np.asarray(S['ids'][split], dtype=np.int64); order = np.argsort(ids)
    Q = np.empty((len(ids), D['learn'].shape[1]), np.float32); Q[order] = D['learn'][ids[order]]; return Q
todo = [s for s in ['train', 'val', 'cal', 'test'] if not os.path.exists(f'{ROOT}/gt/gist/{s}_I.npy')]
if todo:
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    base = np.array(D['base'], dtype=np.float32)   # writable copy
    B = torch.from_numpy(base).to(dev); Bn = (B * B).sum(1)
    for split in todo:
        t = time.time(); Q = split_queries(split)
        I_out = np.empty((len(Q), K), np.int32); D_out = np.empty((len(Q), K), np.float32)
        for s in range(0, len(Q), 1024):
            q = torch.from_numpy(Q[s:s + 1024]).to(dev)
            dist = Bn[None, :] - 2 * q @ B.T + (q * q).sum(1, keepdim=True)
            cand = torch.topk(dist, KC, dim=1, largest=False).indices.cpu().numpy()
            diff = base[cand].astype(np.float64) - Q[s:s + 1024, None, :].astype(np.float64)
            dd = np.einsum('qkd,qkd->qk', diff, diff)
            order = np.lexsort((cand, dd), axis=1)[:, :K]
            I_out[s:s + 1024] = np.take_along_axis(cand, order, 1); D_out[s:s + 1024] = np.take_along_axis(dd, order, 1)
        np.save(f'{ROOT}/gt/gist/{split}_I.npy', I_out); np.save(f'{ROOT}/gt/gist/{split}_D.npy', D_out)
        print(f'gt {split} {I_out.shape} in {time.time() - t:.0f}s', flush=True)
    json.dump({'k': K, 'candidates': KC, 'metric': 'squared L2, float64 re-rank', 'tie_break': 'smaller base id first',
               'row_order': 'split manifest order', 'made_by': 'tools/prepare_gist_data.py'},
              open(f'{ROOT}/gt/gist/meta.json', 'w'), indent=2)
    del B
off = np.asarray(D['groundtruth'])[:, :K]; I = np.load(f'{ROOT}/gt/gist/test_I.npy')
print('test top-100 overlap with the official ground truth: %.5f' % np.mean([len(np.intersect1d(a, b)) / K for a, b in zip(I, off)]))

# 4. Li et al.'s populated GIST1M HNSW index (week 1 cell, Google Drive id of the authors' release)
LI = f'{ROOT}/indexes/gist_hnsw_M16_efc500_lifork.faissindex'
if not args.skip_li_index and not os.path.exists(LI):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
    r = subprocess.run(['gdown', '--fuzzy', 'https://drive.google.com/file/d/13q4kNCazU25pfVLVqpWR5kNr10S0f9-J/view',
                        '-O', LI + '.part'])
    if r.returncode == 0 and os.path.getsize(LI + '.part') > 3_000_000_000:
        os.rename(LI + '.part', LI); print('downloaded the authors\' HNSW index')
    else:
        print('could not download the authors\' HNSW index; week 3 will build one with current Faiss (~30-60 min)')

# 5. week-2 tables for week 5 section F
shutil.copytree(f'{REPO}/results/week2', f'{ROOT}/results/week2', dirs_exist_ok=True)
print('done:', ROOT)
