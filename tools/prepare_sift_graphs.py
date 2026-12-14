"""SIFT1M inputs for tools/thread_scaling.py on a machine without the Google Drive copy (e.g. the Lambda box):

    ROOT/data/sift/{base,query}.npy, ROOT/gt/sift/test_I.npy     texmex SIFT1M (official exact top-100 ground truth)
    ROOT/indexes/sift_hnsw_M16_efc500.faissindex                 HNSW M=16, efConstruction=500 (current Faiss)
    ROOT/indexes/week3_csr/sift_{hnsw,vamana,nsg}.npz            the week-3 graph builders and CSR export, run from
                                                                 week3_graphs_traces.ipynb's own cells (SIFT1M settings)
    ROOT/models/sift/k100/mlp_distilled/pooled/mlp.bin           the week-4 SIFT1M model, from Hugging Face

The graphs are rebuilt, not the Colab originals (multi-threaded builds are not deterministic), so the week-5
thresholds land near, not exactly on, their calibrated recall. thread_scaling.py compares at equal recall against
fixed width on the same graph, so this does not bias the comparison. If you have the Drive copies, put them in
ROOT/indexes/week3_csr/ first and this script skips the builds.

  python tools/prepare_sift_graphs.py --root ~/ann_project [--download-only]
"""
import argparse, json, os, shutil, subprocess, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.path.expanduser('~/ann_project'))
ap.add_argument('--download-only', action='store_true', help='network steps only (data and model), no CPU-heavy builds')
ap.add_argument('--hf-repo', default='ar10067/graph-ann-learned-stopping')
args = ap.parse_args()
ROOT = os.path.abspath(os.path.expanduser(args.root))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RAW, TMP = f'{ROOT}/data/sift', f'{ROOT}/data/raw', f'{ROOT}/_local'
for d in [DATA, RAW, TMP, f'{ROOT}/gt/sift', f'{ROOT}/indexes/week3_csr']:
    os.makedirs(d, exist_ok=True)


def read_vecs(path, dtype):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]; raw = raw.reshape(-1, d + 1)
    assert (raw[:, 0] == d).all(), f'bad file {path}'
    return raw[:, 1:].view(dtype).copy()


# 1. data (network)
if not all(os.path.exists(p) for p in [f'{DATA}/base.npy', f'{DATA}/query.npy', f'{ROOT}/gt/sift/test_I.npy']):
    tar = f'{RAW}/sift.tar.gz'
    if not os.path.exists(tar):
        print('downloading sift.tar.gz (161 MB) ...', flush=True)
        subprocess.run(['wget', '-q', '--tries=10', '-O', tar + '.part', 'ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz'], check=True)
        os.rename(tar + '.part', tar)
    subprocess.run(['tar', '-xzf', tar, '-C', TMP], check=True)
    np.save(f'{DATA}/base.npy', read_vecs(f'{TMP}/sift/sift_base.fvecs', np.float32))
    np.save(f'{DATA}/query.npy', read_vecs(f'{TMP}/sift/sift_query.fvecs', np.float32))
    np.save(f'{ROOT}/gt/sift/test_I.npy', read_vecs(f'{TMP}/sift/sift_groundtruth.ivecs', np.int32).astype(np.int64))
    shutil.rmtree(f'{TMP}/sift')
print('SIFT1M', np.load(f'{DATA}/base.npy', mmap_mode='r').shape, np.load(f'{DATA}/query.npy', mmap_mode='r').shape, flush=True)

# 2. model (network)
mdir = f'{ROOT}/models/sift/k100/mlp_distilled/pooled'
if not os.path.exists(f'{mdir}/mlp.bin'):
    from huggingface_hub import hf_hub_download
    os.makedirs(mdir, exist_ok=True)
    shutil.copy(hf_hub_download(args.hf_repo, 'sift/k100/mlp_distilled/pooled/mlp.bin'), f'{mdir}/mlp.bin')
print('model', f'{mdir}/mlp.bin', flush=True)
if args.download_only:
    sys.exit(0)

# 3. HNSW index (week 1 settings)
hnsw = f'{ROOT}/indexes/sift_hnsw_M16_efc500.faissindex'
if not os.path.exists(f'{ROOT}/indexes/week3_csr/sift_hnsw.npz') and not os.path.exists(hnsw):
    import faiss
    t = time.time()
    X = np.ascontiguousarray(np.load(f'{DATA}/base.npy'), dtype=np.float32)
    faiss.omp_set_num_threads(os.cpu_count())
    idx = faiss.IndexHNSWFlat(X.shape[1], 16); idx.hnsw.efConstruction = 500; idx.add(X)
    faiss.write_index(idx, hnsw + '.part'); os.rename(hnsw + '.part', hnsw)
    json.dump({'faiss': faiss.__version__, 'build_seconds': time.time() - t, 'threads': os.cpu_count(),
               'note': 'rebuilt on Lambda for the thread-scaling run'}, open(hnsw + '.json', 'w'))
    print(f'HNSW built in {time.time() - t:.0f}s', flush=True)

# 4. Vamana and NSG builds + CSR export: the week-3 notebook's own cells, SIFT1M settings, no traces
if not all(os.path.exists(f'{ROOT}/indexes/week3_csr/sift_{g}.npz') for g in ['hnsw', 'vamana', 'nsg']):
    os.environ['ANN_DS'] = 'sift'; os.environ['ANN_ROOT'] = ROOT
    nb = json.load(open(f'{REPO}/week3_graphs_traces.ipynb'))
    cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    def find(marker):
        hits = [c for c in cells if marker in c]
        assert len(hits) == 1, f'week-3 notebook changed: {marker!r} matches {len(hits)} cells'
        return hits[0]
    steps = [find("DS = os.environ.get('ANN_DS'"), find("with stage('1_setup')"),
             "BASE = np.ascontiguousarray(np.load(f'{ROOT}/data/{DS}/base.npy'), dtype=np.float32)\nN, DIM = BASE.shape\n",
             find("open(f'{SRC}/graph_io.py', 'w')"), find("open(f'{SRC}/gtrace.cpp', 'w')"), find("with stage('3_gtrace_compile')"),
             find('BUILDERS = {'), find("CSR_DIR = f'{W3_INDEX}/week3_csr'"), find("with stage('5a_hnsw')"),
             find("with stage('5b_vamana')"), find("with stage('5c_nsg')")]
    ns = {'__name__': '__week3__'}
    for s in steps:
        exec(compile(s, '<week3_graphs_traces.ipynb cell>', 'exec'), ns)
print('graphs:', sorted(f for f in os.listdir(f'{ROOT}/indexes/week3_csr') if f.startswith('sift_')))
