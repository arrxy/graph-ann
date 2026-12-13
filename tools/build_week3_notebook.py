"""Generate week3_graphs_traces.ipynb from the cells below plus src/graph_io.py and src/gtrace.cpp (embedded).

    python tools/build_week3_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIO = open(os.path.join(ROOT, 'src', 'graph_io.py')).read()
CPP = open(os.path.join(ROOT, 'src', 'gtrace.cpp')).read()
assert "'''" not in GIO and "'''" not in CPP

cells = []


def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})


def code(s):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})


md('''
<a href="https://colab.research.google.com/github/arrxy/graph-ann/blob/main/week3_graphs_traces.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
''')

md('''
# Learned early stopping for graph ANN: week 3

Builds the two other graphs on SIFT1M (or GIST1M, see below) (Vamana with the in-memory DiskANN C++ builder, NSG with its reference implementation on an efanna NN-Descent kNN graph), runs one **shared instrumented best-first traversal** (C++, `gtrace`) over HNSW, Vamana and NSG, and collects the checkpoint traces that weeks 4 to 6 train and evaluate on. It also produces the fixed-width recall-vs-work baselines for every graph.

Idempotent like week 1: every stage writes to `MyDrive/ann_project/` and skips itself when its outputs exist, so **Runtime > Run all** is always safe. It reloads the week-1 data, split manifests, ground truth and HNSW index from Drive.

Use a **CPU High-RAM** runtime (no GPU needed). Estimated first-run times on an 8-vCPU High-RAM runtime:

| Stage | First run | Later runs |
|---|---|---|
| 1. Setup, packages, apt | 2 to 4 min | 2 min |
| 2. Week-1 artifacts | 1 min | 1 min |
| 3. `gtrace` compile | 15 s | seconds (cached in `bin/`) |
| 4. DiskANN + efanna + NSG builders | 2 to 4 min | 30 s (cached in `bin/`) |
| 5a. HNSW (week-1 index) to CSR | 2 min | 10 s |
| 5b. Vamana build (R=64, L=125, alpha=1.2) | 5 to 15 min | 10 s |
| 5c. NSG: efanna kNN (K=200) + NSG (L=40, R=50, C=500) | 20 to 45 min | 10 s |
| 6. Fixed-width sweeps (3 graphs x val/cal/test, 16 widths; test single-threaded) | 8 to 15 min | seconds |
| 7. Traces (3 graphs x 4 splits x k=1,10,100, ~110k queries per graph) | 5 to 15 min | seconds |
| 8. Summaries and figures | 2 to 4 min | 2 to 4 min |

Measured locally on a 300k x 128 synthetic set: a full trace (cap 8,192, L=2,048, all three k) costs 2.6 ms per query on one core, and compressed shards take about 5 KB per query for the three k together, so all traces are about 2 GB on Drive. Actual stage times are written to `results/week3/stage_times.json`.

Total first run is roughly 1 to 1.5 hours.

**GIST1M.** The same notebook runs on GIST1M (960-d, 40k train / 5k val / 5k cal / 1k test queries) when `ANN_DS=gist` is set, which the driver notebook `gist_run.ipynb` does. Changes for GIST1M: the NSG README's GIST1M settings, Li et al.'s HNSW index from week 2, a work cap of 65,536 evaluations instead of 8,192 (same beam L=2,048), and a `gist_` prefix on every file in `results/week3/`. Each distance costs about 7x a SIFT1M one, so expect roughly 2 to 4 hours (NSG's kNN graph is downloaded from the NSG authors when possible; building it with NN-Descent adds 1 to 3 hours) and about 5 to 8 GB of traces on Drive.

**DBpedia-OpenAI-1M.** With `ANN_DS=dbpedia` (driver `dbpedia_run.ipynb`, data from `tools/prepare_dbpedia_data.py`) it runs on 949k OpenAI ada-002 embeddings (1,536-d) with 50k held-out train/val/cal queries and 1k test queries. The vectors are normalized to unit length, so squared L2 is 2 − 2 cos and every L2 component (builders, traversal, ground truth) returns the cosine neighbours. HNSW is built with current Faiss, NSG uses the GIST1M build settings on an exact 200-NN graph computed on the GPU, and the trace settings are GIST1M's; files carry a `dbpedia_` prefix.

**Yandex Text-to-Image (T2I-1M).** With `ANN_DS=t2i` (driver `t2i_run.ipynb`, data from `tools/prepare_t2i_data.py`) it runs on the first 1M image embeddings (200-d, Se-ResNeXt) of Yandex Text-to-Image-1B, searched with **text** query embeddings (DSSM), so the queries come from a different distribution than the base: 50k train/val/cal queries from the official learn queries and 1k test queries from the official public queries. The benchmark's metric is inner product and the vectors are not unit-norm, so instead of normalizing (which would change the neighbours) the prepare script applies the exact MIPS-to-L2 reduction: base x -> [x, sqrt(M^2 - |x|^2)] / M with M the largest base norm, query q -> [q/|q|, 0]. Both are unit vectors in 201-d and |q' - x'|^2 = 2 - 2 q.x/(|q| M), so every L2 component returns exactly the inner-product neighbours. Graph and trace settings as for DBpedia (current-Faiss HNSW, NSG with GIST1M settings on an exact 200-NN graph, cap 65,536); files carry a `t2i_` prefix.
''')

md('''
## 1. Setup
Mounts Drive (skipped if already mounted, e.g. by `colab drivemount`). Outside Colab it uses `$ANN_ROOT`, which is how this notebook is smoke-tested on synthetic data (`W3_SMOKE=1` shrinks every parameter).
''')

code('''
import os, sys, time, json, shutil, subprocess
try:
    from google.colab import drive
    IN_COLAB = True
    if not os.path.isdir('/content/drive/MyDrive'):
        drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/ann_project'
    LOCAL = '/content'
except ImportError:
    IN_COLAB = False
    ROOT = os.environ.get('ANN_ROOT', os.path.abspath('ann_project'))
    LOCAL = os.environ.get('ANN_LOCAL', f'{ROOT}/_local')
SMOKE = os.environ.get('W3_SMOKE') == '1'

# Dataset: 'sift' (SIFT1M, the original run), 'gist' (GIST1M, 960-d) or 'dbpedia' (DBpedia OpenAI ada-002, 1536-d,
# unit-normalized so squared L2 orders like cosine) or 't2i' (Yandex Text-to-Image, image base + text queries,
# inner product reduced exactly to L2 in 201-d). The driver notebooks (gist_run, dbpedia_run, t2i_run) set ANN_DS.
DS = os.environ.get('ANN_DS', 'sift')
assert DS in ('sift', 'gist', 'dbpedia', 't2i'), DS
PFX = '' if DS == 'sift' else f'{DS}_'   # result-file prefix, so GIST1M files sit next to the SIFT1M ones
DS_LABEL = {'sift': 'SIFT1M', 'gist': 'GIST1M', 'dbpedia': 'DBpedia-OpenAI-1M', 't2i': 'Yandex T2I-1M'}[DS]
W3_TRACES = f'{ROOT}/traces/week3/{DS}'
W3_RESULTS = f'{ROOT}/results/week3'
W3_INDEX = f'{ROOT}/indexes'
for d in [W3_TRACES, W3_RESULTS, W3_INDEX, f'{ROOT}/bin', LOCAL]:
    os.makedirs(d, exist_ok=True)

TIMES_PATH = f'{W3_RESULTS}/{PFX}stage_times.json'
TIMES = json.load(open(TIMES_PATH)) if os.path.exists(TIMES_PATH) else {}
class stage:
    """Times a stage and records it in results/week3/{PFX}stage_times.json (first real run only)."""
    def __init__(self, name): self.name = name
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a):
        s = time.time() - self.t
        print(f'[{self.name}] {s/60:.1f} min')
        if s > 5 or self.name not in TIMES:
            TIMES[self.name] = round(s, 1)
            json.dump(TIMES, open(TIMES_PATH, 'w'), indent=2)

# Parameters (the proposal's section 3 and 4 settings; SMOKE only for local tests)
VAMANA = dict(R=64, L=125, alpha=1.2)
NSG = dict(K=200, L_knn=200, iters=10, S=10, R_knn=100, L=40, R=50, C=500)   # NSG README settings for SIFT1M
TRACE = dict(L=2048, cap=8192, stride=128, ks=[1, 10, 100], chunk=20000)
L_GRID = [10, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
if DS == 'gist':
    NSG = dict(K=400, L_knn=400, iters=12, S=15, R_knn=100, L=60, R=70, C=500)   # NSG README settings for GIST1M
    # GIST1M needs ~7x the work of SIFT1M for the same recall (week 2: ~11k evals for recall@1 0.99 on HNSW),
    # so the work cap grows from 8,192 to 65,536; the beam stays 2,048 so the trace still contains every
    # fixed-width search in L_GRID. Smaller chunks keep a chunk's trace arrays under ~3 GB.
    TRACE = dict(L=2048, cap=65536, stride=128, ks=[1, 10, 100], chunk=5000)
if DS in ('dbpedia', 't2i'):
    # No NSG README settings for these sets (T2I: same choices; text queries need far more work than image
    # queries would, so the GIST1M cap is kept): the GIST1M ones (L=60, R=70, C=500) on an exact 200-NN graph that
    # tools/prepare_{dbpedia,t2i}_data.py computes on the GPU (NN-Descent parameters are then unused). Same trace
    # settings as GIST1M: 1,536-d distances cost ~1.6x a GIST1M one.
    NSG = dict(K=200, L_knn=200, iters=10, S=10, R_knn=100, L=60, R=70, C=500)
    TRACE = dict(L=2048, cap=65536, stride=128, ks=[1, 10, 100], chunk=5000)
SPLITS = ['train', 'val', 'cal', 'test']
FW_SPLITS = ['val', 'cal', 'test']        # fixed-width sweeps (train is not needed for calibration)
if SMOKE:
    VAMANA = dict(R=32, L=50, alpha=1.2)
    NSG = dict(K=40, L_knn=50, iters=6, S=10, R_knn=50, L=30, R=24, C=100)
    TRACE = dict(L=512, cap=2048, stride=128, ks=[1, 10, 100], chunk=700)
    L_GRID = [10, 16, 32, 64, 128, 256, 512]
NTHREADS = os.cpu_count()
print('ROOT =', ROOT, '| Colab:', IN_COLAB, '| smoke:', SMOKE, '| cores:', NTHREADS)
''')

md('''
Packages: `faiss-cpu` (to read the week-1 HNSW index), `pybind11` (to compile `gtrace`), and the apt libraries the DiskANN builder links against (MKL, Boost program_options, libaio, tcmalloc). The apt step runs every session because a restored binary still needs these shared libraries.
''')

code('''
with stage('1_setup'):
    if IN_COLAB:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faiss-cpu', 'pybind11', 'pandas', 'matplotlib'], check=True)
        APT = ['cmake', 'g++', 'libboost-program-options-dev', 'libboost-dev', 'libaio-dev',
               'libgoogle-perftools-dev', 'libmkl-full-dev', 'libopenblas-dev']
        env = dict(os.environ, DEBIAN_FRONTEND='noninteractive')
        subprocess.run('apt-get -qq update > /dev/null && apt-get -qq install -y ' + ' '.join(APT) + ' > /dev/null',
                       shell=True, check=True, env=env)
import numpy as np, pandas as pd, faiss
print('faiss', faiss.__version__, '| numpy', np.__version__)
''')

md('''
## 2. Week-1 artifacts
Base vectors, the split manifests (`splits/{ds}_splits.json`) and exact top-100 ground truth (`gt/{ds}/{split}_I.npy`), in manifest order. Query vectors for train/val/cal come from the learn file, test from the official query file.
''')

code('''
with stage('2_week1_artifacts'):
    need = [f'{ROOT}/data/{DS}/base.npy', f'{ROOT}/data/{DS}/learn.npy', f'{ROOT}/data/{DS}/query.npy',
            f'{ROOT}/splits/{DS}_splits.json'] + [f'{ROOT}/gt/{DS}/{s}_I.npy' for s in SPLITS]
    missing = [p for p in need if not os.path.exists(p)]
    assert not missing, f'run the week-1 notebook first; missing {missing}'
    BASE = np.ascontiguousarray(np.load(f'{ROOT}/data/{DS}/base.npy', mmap_mode='r'), dtype=np.float32)
    LEARN = np.load(f'{ROOT}/data/{DS}/learn.npy', mmap_mode='r')
    QUERY = np.load(f'{ROOT}/data/{DS}/query.npy', mmap_mode='r')
    SPL = json.load(open(f'{ROOT}/splits/{DS}_splits.json'))
    N, DIM = BASE.shape

    def split_queries(split):
        if split == 'test':
            return np.ascontiguousarray(QUERY, dtype=np.float32)
        ids = np.asarray(SPL['ids'][split], dtype=np.int64)
        order = np.argsort(ids)
        Q = np.empty((len(ids), LEARN.shape[1]), np.float32)
        Q[order] = LEARN[ids[order]]
        return Q

    QS = {s: split_queries(s) for s in SPLITS}
    GTI = {s: np.load(f'{ROOT}/gt/{DS}/{s}_I.npy').astype(np.int32) for s in SPLITS}
    for s in SPLITS:
        assert len(QS[s]) == len(GTI[s]), s
print('base', BASE.shape, {s: len(QS[s]) for s in SPLITS})
''')

md('''
## 3. The shared traversal (`gtrace`)
`src/graph_io.py` and `src/gtrace.cpp` from the repo are embedded below and written to local disk. `gtrace` is compiled with `-O3 -mavx2 -mfma -fopenmp` and the `.so` is cached in `bin/` keyed by source hash and Python version.

**Search.** Best-first search with a result pool of width L (hnswlib/Faiss style): pop the closest unexpanded candidate, stop when the pool holds L results and that candidate is worse than the L-th (*frontier exhausted*) or when base-layer distance evaluations reach the cap (*capped*), else evaluate all unvisited neighbours. Ties break by (distance, id). HNSW keeps Faiss's greedy upper-layer descent (its evaluations are reported separately as `q_upper_ndis`); Vamana starts at the DiskANN medoid and NSG at its navigating node. With a large L, the expansion sequence is a prefix-superset of every fixed-width search with smaller L, so stopping a wide search early is the search a stopping policy runs; the local tests check this replay property.

**Checkpoints.** At the first completed expansion after each multiple of 128 base-layer evaluations, for each k in {1, 10, 100}: the 24 features of proposal section 4 (squared L2 distances; ratios use the current k-th distance plus a protected epsilon), `n_hit` = |current top-k ∩ exact top-k|, and per query the exact discovery time of each exact neighbour (`disc`), so gains y_H(q,t) = r(t+H) − r(t) can be labelled exactly. After frontier exhaustion r is held constant; horizons past a capped trace's end are masked.

| # | feature | # | feature |
|---|---|---|---|
| 0 | ndis (base-layer evals) | 12 | d_entry |
| 1 | n_expansions | 13 | n_insertions into top-k |
| 2 | frontier_size (unexpanded, inside the width-L pool) | 14 | evals_per_expansion |
| 3 | evals_since_change of the top-k | 15-17 | dk_change at lags 1, 2, 4: d_k(t)/d_k(lag) − 1 |
| 4 | k | 18-20 | turnover at lags 1, 2, 4: share of current top-k absent at lag |
| 5-8 | d_1, d_q1, d_q2, d_q3 over d_k (ranks ceil(k/4), ceil(k/2), ceil(3k/4)) | 21-23 | missing-history flags at lags 1, 2, 4 |
| 9-11 | frontier min / d_k (0 if empty), entry / d_k, d_k | | |
''')

code("SRC = f'{LOCAL}/w3src'\nos.makedirs(SRC, exist_ok=True)\nopen(f'{SRC}/graph_io.py', 'w').write(r'''" + GIO + "''')\nprint('wrote', f'{SRC}/graph_io.py')")
code("open(f'{SRC}/gtrace.cpp', 'w').write(r'''" + CPP + "''')\nprint('wrote', f'{SRC}/gtrace.cpp')")

code('''
with stage('3_gtrace_compile'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pybind11'], check=True)
    sys.path.insert(0, SRC)
    import importlib, graph_io as gio
    gio = importlib.reload(gio)
    gt = gio.compile_gtrace(f'{SRC}/gtrace.cpp', f'{LOCAL}/gtrace_build', cache_dir=f'{ROOT}/bin')
    GTRACE_SHA = gio.file_sha(f'{SRC}/gtrace.cpp')
print('gtrace', GTRACE_SHA, '|', gt.NFEAT, 'features')
''')

md('''
## 4. Graph builders
Pinned commits: DiskANN `cpp_main` (the C++ code base; `main` is now Rust), efanna_graph for the NN-Descent kNN graph, and the NSG reference code. Built portable (`-mavx2 -mfma`, no `-march=native`) so the cached binaries in `bin/week3_builders.tar.gz` run on any Colab CPU. efanna is compiled without its Faiss-dependent PQ index, which NSG does not need.
''')

code('''
BUILDERS = {
    'DiskANN': ('https://github.com/microsoft/DiskANN', '78256bbab4685e1774e78d331e081a153be26823'),
    'efanna_graph': ('https://github.com/ZJULearning/efanna_graph', '6d741ad44a3c565507f86d955917dc028ffe67bc'),
    'nsg': ('https://github.com/ZJULearning/nsg', '5ec8fadf6af71b6b48a486bbaa28c8b7cae34275'),
}
BIN = f'{LOCAL}/w3bin'
BUILDERS_TAR = f'{ROOT}/bin/week3_builders.tar.gz'
EXES = ['build_memory_index', 'test_nndescent', 'test_nsg_index']

def sh(cmd):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd))
    subprocess.run(cmd, check=True, shell=isinstance(cmd, str))

def fetch(name):
    url, sha = BUILDERS[name]
    dst = f'{LOCAL}/w3ext/{name}'
    if not os.path.isdir(dst):
        os.makedirs(dst)
        sh(f'cd {dst} && git init -q && git remote add origin {url} && git fetch -q --depth 1 origin {sha} && git checkout -q FETCH_HEAD')
    return dst

def build_builders():
    os.makedirs(BIN, exist_ok=True)
    j = os.cpu_count()
    d = fetch('DiskANN')
    # Colab ships Intel OpenMP (libiomp5) in /usr/local/lib, where DiskANN's CMake does not look
    omp = '-DOMP_PATH=/usr/local/lib' if os.path.exists('/usr/local/lib/libiomp5.so') else ''
    sh(f'mkdir -p {d}/build && cd {d}/build && cmake -DCMAKE_BUILD_TYPE=Release -DPORTABLE=ON {omp} .. > cmake.log 2>&1 '
       f'&& make -j{j} build_memory_index > make.log 2>&1')
    shutil.copy(f'{d}/build/apps/build_memory_index', BIN)
    d = fetch('efanna_graph')
    sh(f'cd {d} && g++ -std=c++11 -O3 -mavx2 -mfma -fopenmp -DINFO -Iinclude src/index.cpp src/index_graph.cpp '
       f'src/index_random.cpp tests/test_nndescent.cpp -o {BIN}/test_nndescent')
    d = fetch('nsg')
    sh(f"cd {d} && sed -i 's/-march=native/-mavx2 -mfma/' CMakeLists.txt && mkdir -p build && cd build "
       f"&& cmake -DCMAKE_BUILD_TYPE=Release .. > cmake.log 2>&1 && make -j{j} test_nsg_index > make.log 2>&1")
    shutil.copy(f'{d}/build/tests/test_nsg_index', BIN)
    json.dump({k: {'repo': v[0], 'commit': v[1]} for k, v in BUILDERS.items()}, open(f'{BIN}/BUILD_INFO.json', 'w'), indent=2)
    sh(f'tar -czf {BUILDERS_TAR} -C {LOCAL} w3bin')

with stage('4_builders'):
    if all(os.path.exists(f'{BIN}/{e}') for e in EXES):
        print('builders present in', BIN)
    elif os.path.exists(BUILDERS_TAR):
        sh(f'tar -xzf {BUILDERS_TAR} -C {LOCAL}'); print('restored builders from', BUILDERS_TAR)
    else:
        build_builders()
    for e in EXES:
        r = subprocess.run(['ldd', f'{BIN}/{e}'], capture_output=True, text=True).stdout
        assert 'not found' not in r, f'{e} is missing shared libraries:\\n{r}'
print(open(f'{BIN}/BUILD_INFO.json').read())
''')

md('''
## 5. Graphs
Every graph is stored in its native format plus a CSR copy (`indexes/week3_csr/{ds}_{graph}.npz`: `offsets`, `neighbors`, `entry`, and for HNSW the raw upper-layer arrays) that later weeks load straight into `gtrace.Graph`. Metadata (parameters, build time, threads, entry point, degree statistics, reachability from the entry) goes next to each graph as `.json`.

**Seeds and determinism.** None of the three builders is deterministic when multi-threaded (HNSW insertion order, Vamana's parallel passes, NN-Descent's `rand()`-seeded sampling), so each graph is built once and reused from Drive; the saved files are the reference.
''')

code('''
CSR_DIR = f'{W3_INDEX}/week3_csr'
os.makedirs(CSR_DIR, exist_ok=True)
GRAPHS, GMETA = {}, {}

def csr_path(name): return f'{CSR_DIR}/{DS}_{name}.npz'

def save_csr(name, off, nbr, entry, meta, upper=None):
    tmp = f'{LOCAL}/{DS}_{name}_csr.npz'
    extra = {f'upper_{k}': np.asarray(v) for k, v in (upper or {}).items()}
    np.savez(tmp, offsets=off, neighbors=nbr, entry=np.int64(entry), **extra)
    shutil.copy(tmp, csr_path(name)); os.remove(tmp)
    json.dump(meta, open(csr_path(name)[:-4] + '.json', 'w'), indent=2)

def load_csr(name):
    z = np.load(csr_path(name))
    upper = {k[6:]: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files if k.startswith('upper_')}
    meta = json.load(open(csr_path(name)[:-4] + '.json'))
    return z['offsets'], z['neighbors'], int(z['entry']), upper or None, meta

def make_graph(off, nbr, entry, upper=None):
    g = gt.Graph(BASE, off, nbr, entry)
    if upper:
        g.set_hnsw_upper(upper['neighbors'], upper['offsets'], upper['cum_nneighbor_per_level'], upper['levels'],
                         int(upper['entry_point']), int(upper['max_level']))
    return g

def graph_meta(name, off, nbr, entry, extra):
    m = {'dataset': DS, 'graph': name, 'n': int(N), 'entry_point': int(entry), **gio.degree_stats(off),
         'reachable_from_entry': gio.reachable_fraction(off, nbr, entry, N), **extra}
    print(name, {k: m[k] for k in ['avg_out_degree', 'max_out_degree', 'reachable_from_entry', 'entry_point']})
    return m
''')

md('''
### 5a. HNSW (M=16, efConstruction=500)
SIFT1M: the week-1 index `indexes/sift_hnsw_M16_efc500.faissindex`. GIST1M: Li et al.'s own index from week 2 (`indexes/gist_hnsw_M16_efc500_lifork.faissindex`, written by their Faiss 1.5.2 fork), read with current Faiss; if that fails, an index with the same parameters is built with current Faiss and cached as `indexes/gist_hnsw_M16_efc500.faissindex`. Its base layer becomes the CSR graph and the upper layers are kept for the descent. The "entry point" recorded is Faiss's top-level entry; the base-layer entry is query dependent.
''')

code('''
def hnsw_index_path():
    """Path of the HNSW index this dataset uses, building one with current Faiss if needed (GIST1M fallback)."""
    if DS == 'sift':
        return f'{W3_INDEX}/sift_hnsw_M16_efc500.faissindex'
    li, own = f'{W3_INDEX}/{DS}_hnsw_M16_efc500_lifork.faissindex', f'{W3_INDEX}/{DS}_hnsw_M16_efc500.faissindex'
    if os.path.exists(own):
        return own
    if os.path.exists(li):
        try:
            i = faiss.read_index(li)
            if i.ntotal == N and i.d == DIM and hasattr(i, 'hnsw'):
                return li
            print('Li et al. index has the wrong shape:', i.ntotal, i.d)
        except Exception as e:
            print('current Faiss cannot read the Li et al. index:', repr(e)[:300])
    print('building HNSW (M=16, efConstruction=500) with current Faiss ...')
    t = time.time()
    faiss.omp_set_num_threads(NTHREADS)
    i = faiss.IndexHNSWFlat(DIM, 16); i.hnsw.efConstruction = 500; i.add(BASE)
    secs = time.time() - t
    faiss.write_index(i, f'{LOCAL}/hnsw_tmp.faissindex'); shutil.copy(f'{LOCAL}/hnsw_tmp.faissindex', own)
    json.dump({'faiss': faiss.__version__, 'build_seconds': secs, 'threads': NTHREADS}, open(own + '.json', 'w'))
    return own

with stage('5a_hnsw'):
    HNSW_PATH = hnsw_index_path()
    if not os.path.exists(csr_path('hnsw')):
        assert os.path.exists(HNSW_PATH), 'HNSW index missing (week 1 for SIFT1M)'
        idx = faiss.read_index(HNSW_PATH)
        off, nbr, upper = gio.hnsw_arrays(idx)
        wk1 = json.load(open(HNSW_PATH + '.json')) if os.path.exists(HNSW_PATH + '.json') else {}
        if HNSW_PATH.endswith('_lifork.faissindex'): wk1.setdefault('faiss', "1.5.2 (Li et al. fork, authors' index)")
        meta = graph_meta('hnsw', off, nbr, upper['entry_point'],
                          {'builder': f'faiss IndexHNSWFlat {wk1.get("faiss", "")}', 'params': {'M': 16, 'efConstruction': 500},
                           'build_seconds': wk1.get('build_seconds'), 'threads': wk1.get('threads'),
                           'max_level': upper['max_level'], 'graph_file': HNSW_PATH,
                           'seed': 'Faiss default level RNG (seed 12345); multi-threaded insertion is not deterministic'})
        save_csr('hnsw', off, nbr, upper['entry_point'], meta, upper)
        del idx
    off, nbr, ep, upper, GMETA['hnsw'] = load_csr('hnsw')
    GRAPHS['hnsw'] = make_graph(off, nbr, ep, upper)
print(GMETA['hnsw'])
''')

md('''
### 5b. Vamana (DiskANN in-memory builder)
R=64, L=125, alpha=1.2, full precision, L2. The entry is DiskANN's start point (the medoid), stored in the graph header.
''')

code('''
VAM_NAME = f'{DS}_vamana_R{VAMANA["R"]}_L{VAMANA["L"]}_a{VAMANA["alpha"]}'
VAM_PATH = f'{W3_INDEX}/{VAM_NAME}'
FBIN = f'{LOCAL}/{DS}_base.fbin'
with stage('5b_vamana'):
    if not os.path.exists(csr_path('vamana')):
        if not os.path.exists(VAM_PATH):
            if not os.path.exists(FBIN): gio.write_fbin(FBIN, BASE)
            prefix = f'{LOCAL}/{VAM_NAME}'
            secs = gio.build_vamana(BIN, FBIN, prefix, threads=NTHREADS, log=f'{LOCAL}/{VAM_NAME}.log', **VAMANA)
            shutil.copy(prefix, VAM_PATH); shutil.copy(f'{LOCAL}/{VAM_NAME}.log', VAM_PATH + '.build.log')
            json.dump({'build_seconds': secs, 'threads': NTHREADS}, open(VAM_PATH + '.time.json', 'w'))
        tinfo = json.load(open(VAM_PATH + '.time.json'))
        off, nbr, ep, hdr = gio.load_diskann_graph(VAM_PATH, N)
        meta = graph_meta('vamana', off, nbr, ep,
                          {'builder': 'DiskANN build_memory_index (cpp_main ' + BUILDERS['DiskANN'][1][:10] + ')',
                           'params': VAMANA, **tinfo, 'header': hdr, 'graph_file': VAM_PATH,
                           'seed': 'not settable; parallel build is not deterministic'})
        save_csr('vamana', off, nbr, ep, meta)
    off, nbr, ep, _, GMETA['vamana'] = load_csr('vamana')
    GRAPHS['vamana'] = make_graph(off, nbr, ep)
print(GMETA['vamana'])
''')

md('''
### 5c. NSG (reference implementation on an approximate kNN graph)
efanna NN-Descent kNN graph (K=200, L=200, iter=10, S=10, R=100), then NSG with L=40, R=50, C=500: the settings the NSG README gives for SIFT1M. For GIST1M the README's settings are K=400, L=400, iter=12, S=15, R=100 and L=60, R=70, C=500; the authors publish that exact kNN graph (`gist_400nn.graph`), so it is downloaded and size-checked first, and built with NN-Descent only if the download fails. The kNN graph (0.8 to 1.6 GB) stays on local disk; only the NSG graph is saved. The entry is NSG's navigating node, and the shared traversal starts from that single node (the reference search also seeds its pool with random nodes; holding one entry routine fixed across policies is what the proposal asks for).
''')

code('''
NSG_NAME = f'{DS}_nsg_L{NSG["L"]}_R{NSG["R"]}_C{NSG["C"]}'
NSG_PATH = f'{W3_INDEX}/{NSG_NAME}.nsg'
FVECS = f'{LOCAL}/{DS}_base.fvecs'
with stage('5c_nsg'):
    if not os.path.exists(csr_path('nsg')):
        if not os.path.exists(NSG_PATH):
            if not os.path.exists(FVECS): gio.write_fvecs(FVECS, BASE)
            knn = f'{LOCAL}/{DS}_efanna_K{NSG["K"]}.knng'
            knn_src = 'efanna NN-Descent (built here)'
            exact = f'{W3_INDEX}/{DS}_exact_knn_K{NSG["K"]}.knng'     # DBpedia, T2I: exact kNN graph from the GPU
            if not os.path.exists(knn) and os.path.exists(exact) and \
                    os.path.getsize(exact) == N * (1 + NSG['K']) * 4:
                shutil.copy(exact, knn); knn_src = f'exact {NSG["K"]}-NN graph ({exact}, tools/prepare_{DS}_data.py)'
                print('using the exact kNN graph', exact)
            if DS == 'gist' and not SMOKE and not os.path.exists(knn):
                url = 'http://downloads.zjulearning.org.cn/nsg/gist_400nn.graph'
                r = subprocess.run(['wget', '-q', '--timeout=60', '--tries=3', '-O', knn + '.part', url])
                want = N * (1 + NSG['K']) * 4
                if r.returncode == 0 and os.path.getsize(knn + '.part') == want:
                    os.rename(knn + '.part', knn); knn_src = url + ' (NSG authors, same settings)'
                    print("downloaded the authors' GIST1M kNN graph")
                else:
                    print('kNN graph download failed; building it with NN-Descent (slow on GIST1M)')
                    if os.path.exists(knn + '.part'): os.remove(knn + '.part')
            secs = gio.build_nsg(BIN, BIN, FVECS, knn, f'{LOCAL}/{NSG_NAME}.nsg', log_dir=LOCAL, **NSG)
            shutil.copy(f'{LOCAL}/{NSG_NAME}.nsg', NSG_PATH)
            for lg in ['efanna_knn.log', 'nsg_build.log']:
                if os.path.exists(f'{LOCAL}/{lg}'): shutil.copy(f'{LOCAL}/{lg}', f'{W3_INDEX}/{NSG_NAME}.{lg}')
            json.dump({**secs, 'threads': NTHREADS, 'knn_source': knn_src}, open(NSG_PATH + '.time.json', 'w'))
        tinfo = json.load(open(NSG_PATH + '.time.json'))
        off, nbr, ep, hdr = gio.load_nsg_graph(NSG_PATH, N)
        meta = graph_meta('nsg', off, nbr, ep,
                          {'builder': 'efanna_graph test_nndescent ' + BUILDERS['efanna_graph'][1][:10] +
                                      ' + nsg test_nsg_index ' + BUILDERS['nsg'][1][:10],
                           'params': NSG, **tinfo, 'header': hdr, 'graph_file': NSG_PATH,
                           'seed': 'C rand() default seed; OpenMP build is not deterministic'})
        save_csr('nsg', off, nbr, ep, meta)
    off, nbr, ep, _, GMETA['nsg'] = load_csr('nsg')
    GRAPHS['nsg'] = make_graph(off, nbr, ep)
print(GMETA['nsg'])
''')

code('''
rows = []
for name, m in GMETA.items():
    rows.append({'graph': name, 'builder': m['builder'], 'params': json.dumps(m['params']),
                 'avg_out_degree': round(m['avg_out_degree'], 2), 'max_out_degree': m['max_out_degree'],
                 'entry_point': m['entry_point'], 'reachable_from_entry': m['reachable_from_entry'],
                 'build_minutes': round((m.get('build_seconds') or (m.get('knn_seconds', 0) + m.get('nsg_seconds', 0)) or float('nan')) / 60, 1),
                 'threads': m.get('threads')})
graphs_df = pd.DataFrame(rows)
graphs_df.to_csv(f'{W3_RESULTS}/{PFX}graphs.csv', index=False)
json.dump(GMETA, open(f'{W3_RESULTS}/{PFX}graphs.json', 'w'), indent=2, default=str)
graphs_df
''')

md('''
## 6. Fixed-width baselines
For every graph and width L in the grid, one shared fixed-width search per query returns the top min(L, 100), so recall@1, @10 and @100 come from the same run (recall@100 only for L ≥ 100). Test queries run single-threaded so per-query latency is meaningful; val and cal run multi-threaded (latency left empty). HNSW's native Faiss search is swept on test as a cross-check of the shared implementation.

Outputs: `results/week3/fixed_width_{graph}_{split}.csv` (means; GIST1M files carry a `gist_` prefix) and per-query arrays `traces/week3/{ds}/{graph}/fixed_width/{split}.npz` (`L_grid`, `rec1`, `rec10`, `rec100` [nL, Q], `ndis`, `upper_ndis`, `hops`, `latency_ms`, `end_reason`).
''')

code('''
def overlap(I, G, k):
    """Per-query |I[:, :k] ∩ G[:, :k]| / k, vectorised in chunks."""
    out = np.empty(len(I), np.float32)
    for s in range(0, len(I), 2000):
        a, b = I[s:s + 2000, :k], G[s:s + 2000, :k]
        out[s:s + 2000] = (a[:, :, None] == b[:, None, :]).any(2).sum(1) / k
    return out

def fixed_width_sweep(name, split):
    csv = f'{W3_RESULTS}/{PFX}fixed_width_{name}_{split}.csv'
    npz = f'{W3_TRACES}/{name}/fixed_width/{split}.npz'
    if os.path.exists(csv) and os.path.exists(npz):
        return pd.read_csv(csv)
    g, Q, G = GRAPHS[name], QS[split], GTI[split]
    timed = split == 'test'
    nL, nq = len(L_GRID), len(Q)
    A = {key: np.full((nL, nq), np.nan, np.float32) for key in ['rec1', 'rec10', 'rec100', 'latency_ms']}
    A.update({key: np.zeros((nL, nq), np.int32) for key in ['ndis', 'upper_ndis', 'hops']})
    A['end_reason'] = np.zeros((nL, nq), np.int8)
    rows = []
    for li, L in enumerate(L_GRID):
        kk = min(L, 100)
        r = gt.fixed_width(g, Q, L=L, k=kk, nthreads=1 if timed else NTHREADS)
        for k in [1, 10, 100]:
            if k <= kk: A[f'rec{k}'][li] = overlap(r['I'], G, k)
        A['ndis'][li], A['upper_ndis'][li], A['hops'][li] = r['ndis'], r['upper_ndis'], r['hops']
        A['end_reason'][li] = r['end_reason']
        if timed: A['latency_ms'][li] = r['latency_ms']
        rows.append({'graph': name, 'split': split, 'L': L,
                     'recall@1': np.nanmean(A['rec1'][li]), 'recall@10': np.nanmean(A['rec10'][li]) if kk >= 10 else np.nan,
                     'recall@100': np.nanmean(A['rec100'][li]) if kk >= 100 else np.nan,
                     'ndis': float(r['ndis'].mean()), 'upper_ndis': float(r['upper_ndis'].mean()),
                     'hops': float(r['hops'].mean()), 'latency_ms': float(r['latency_ms'].mean()) if timed else np.nan,
                     'latency_p95_ms': float(np.percentile(r['latency_ms'], 95)) if timed else np.nan})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    np.savez_compressed(npz, L_grid=np.array(L_GRID), **A)
    df.to_csv(csv, index=False)
    return df

with stage('6_fixed_width'):
    FW = {}
    for name in GRAPHS:
        for split in FW_SPLITS:
            t = time.time(); FW[(name, split)] = fixed_width_sweep(name, split)
            print(f'{name}/{split}: {time.time() - t:.0f}s')
    # native Faiss HNSW on test, same widths
    nat_csv = f'{W3_RESULTS}/{PFX}fixed_width_hnsw_native_test.csv'
    if not os.path.exists(nat_csv):
        idx = faiss.read_index(HNSW_PATH)
        faiss.omp_set_num_threads(1)
        Q, G = QS['test'], GTI['test']
        rows = []
        for L in L_GRID:
            kk = min(L, 100)
            idx.hnsw.efSearch = L
            st = faiss.cvar.hnsw_stats; st.reset(); t = time.perf_counter()
            _, I = idx.search(Q, kk)
            lat = (time.perf_counter() - t) / len(Q) * 1e3
            rows.append({'graph': 'hnsw_native', 'split': 'test', 'L': L, 'recall@1': overlap(I, G, 1).mean(),
                         'recall@10': overlap(I, G, 10).mean() if kk >= 10 else np.nan,
                         'recall@100': overlap(I, G, 100).mean() if kk >= 100 else np.nan,
                         'ndis_incl_upper': st.ndis / len(Q), 'latency_ms': lat})
        faiss.omp_set_num_threads(NTHREADS)
        pd.DataFrame(rows).to_csv(nat_csv, index=False); del idx
    FW_NATIVE = pd.read_csv(nat_csv)

fw_test = pd.concat([FW[(n, 'test')] for n in GRAPHS])
fw_test.round(4)
''')

code('''
cmp = FW[('hnsw', 'test')].merge(FW_NATIVE, on='L', suffixes=('_shared', '_native'))
cmp['ndis_shared_incl_upper'] = cmp['ndis'] + cmp['upper_ndis']
print('HNSW shared traversal vs native Faiss on test (same width):')
cmp[['L', 'recall@1_shared', 'recall@1_native', 'recall@100_shared', 'recall@100_native',
     'ndis_shared_incl_upper', 'ndis_incl_upper', 'latency_ms_shared', 'latency_ms_native']].round(4)
''')

code('''
import matplotlib
import matplotlib.pyplot as plt
INK, MUTED, GRID = '#1f2328', '#59636e', '#e6e8eb'
COL = {'hnsw': '#2f6fb3', 'vamana': '#c4532d', 'nsg': '#2e8b57'}
LABEL = {'hnsw': 'HNSW (M=16)', 'vamana': f'Vamana (R={VAMANA["R"]})', 'nsg': f'NSG (R={NSG["R"]})'}

def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc='left', fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED); ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    for sp in ['left', 'bottom']: ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)

def save(fig, stem):
    for ext in ['png', 'pdf']:
        fig.savefig(f'{W3_RESULTS}/{PFX}{stem}.{ext}', dpi=300, bbox_inches='tight')
    print('saved', f'{W3_RESULTS}/{PFX}{stem}.png/.pdf')

for xcol, xlabel, stem in [('ndis', 'mean base-layer distance evaluations', 'fixed_width_recall_vs_ndis'),
                           ('latency_ms', 'mean single-thread latency (ms)', 'fixed_width_recall_vs_latency')]:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=120)
    for ax, k in zip(axes, [1, 10, 100]):
        col = f'recall@{k}'
        for name in GRAPHS:
            s = FW[(name, 'test')].dropna(subset=[col])
            ax.plot(s[xcol], s[col], color=COL[name], lw=2, marker='o', ms=4, mec='white', mew=0.8, label=LABEL[name])
        if xcol == 'latency_ms':
            s = FW_NATIVE.dropna(subset=[col])
            ax.plot(s['latency_ms'], s[col], color=COL['hnsw'], lw=1.2, ls='--', label='HNSW (native Faiss)')
        ax.set_xscale('log')
        style(ax, f'Recall@{k}', xlabel, f'mean recall@{k}')
    axes[0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle(f'Fixed-width best-first search on {DS_LABEL}, {len(QS["test"]):,} official queries, shared traversal',
                 x=0.01, ha='left', color=INK, fontsize=12)
    fig.tight_layout(); save(fig, stem); plt.show()
''')

md('''
## 7. Trace collection
For each graph and split, queries are traced in chunks with beam L=2048 and a cap of 8,192 base-layer evaluations (65,536 on GIST1M), logging k = 1, 10 and 100 from the same traversal. One shard per (graph, k, split): `traces/week3/{ds}/{graph}/k{k}/{split}.npz` plus a `.json` with the metadata. Shards that already exist are skipped.

Per checkpoint: `qrow` (row in manifest/GT order), `ckpt` (= ndis // 128), `ndis`, `n_hit`, `n_res`, `feats` [N, 24] float32. Per query: `q_start`, `q_len`, `q_end_reason` (0 frontier exhausted, 1 cap), `q_final_ndis`, `q_final_hit`, `q_upper_ndis`, `disc` [Q, k] (base-layer ndis at which the r-th exact neighbour was first evaluated, −1 never). Labels: `gio.gain_labels(shard, k)`.
''')

code('''
def shard_path(name, k, split): return f'{W3_TRACES}/{name}/k{k}/{split}.npz'

def collect(name, split):
    ks = TRACE['ks']
    if all(os.path.exists(shard_path(name, k, split)) for k in ks):
        return 'cached'
    Q, G = QS[split], GTI[split]
    parts = []
    for s in range(0, len(Q), TRACE['chunk']):
        parts.append(gt.trace(GRAPHS[name], Q[s:s + TRACE['chunk']], G[s:s + TRACE['chunk']], L=TRACE['L'],
                              cap=TRACE['cap'], ks=ks, stride=TRACE['stride'], nthreads=NTHREADS))
    tr = gio.concat_traces(parts) if len(parts) > 1 else parts[0]
    del parts
    for k in ks:
        meta = {'dataset': DS, 'graph': name, 'k': k, 'split': split, 'n_queries': int(len(Q)),
                'stride': TRACE['stride'], 'cap': TRACE['cap'], 'beam_L': TRACE['L'],
                'distance': 'squared L2 (float32)', 'feature_names': list(gt.FEATURE_NAMES),
                'entry_point': GMETA[name]['entry_point'], 'graph_file': GMETA[name]['graph_file'],
                'csr_file': csr_path(name), 'build_params': GMETA[name]['params'],
                'gtrace_sha': GTRACE_SHA, 'row_order': f'split manifest order (gt/{DS}/{split}_I.npy)',
                'end_reason': {'0': 'frontier exhausted', '1': 'cap'}}
        tmp = f'{LOCAL}/shard_{name}_{k}_{split}.npz'
        gio.save_shard(tmp, tr, k, meta)
        os.makedirs(os.path.dirname(shard_path(name, k, split)), exist_ok=True)
        shutil.copy(tmp, shard_path(name, k, split)); shutil.copy(tmp[:-4] + '.json', shard_path(name, k, split)[:-4] + '.json')
        os.remove(tmp); os.remove(tmp[:-4] + '.json')
    return f'{len(Q)} queries, capped {np.mean(tr["q_end_reason"] == 1):.3f}'

with stage('7_traces'):
    for name in GRAPHS:
        for split in ['val', 'cal', 'test', 'train']:
            t = time.time()
            print(f'{name}/{split}:', collect(name, split), f'({time.time() - t:.0f}s)')
''')

md('''
## 8. Trace summaries, labels and oracle stopping
For each shard: queries, checkpoints, share capped / exhausted, final recall, the oracle stopping point (first checkpoint where the query reaches recall 0.95 at k=100 or 10, recall 1 at k=1), and label statistics for y_128 and y_512. The figure shows mean recall r(t) along the traces next to the fixed-width curves, and the distribution of oracle stopping work.
''')

code('''
TARGET = {1: 1.0, 10: 0.9, 100: 0.95}
rows, ORACLE, CURVES = [], {}, {}
for name in GRAPHS:
    for k in TRACE['ks']:
        for split in SPLITS:
            p = shard_path(name, k, split)
            z = dict(np.load(p))
            labels, r_t = gio.gain_labels(z, k)
            hit = z['n_hit'] / k
            # oracle stop: first checkpoint reaching the target; censored if never reached
            reach = hit >= TARGET[k] - 1e-9
            first = np.full(len(z['q_len']), np.nan)
            idx = np.flatnonzero(reach)
            q_of = z['qrow'][idx]
            uq, pos = np.unique(q_of, return_index=True)
            first[uq] = z['ndis'][idx[pos]]
            ORACLE[(name, k, split)] = first
            if split == 'val':
                ts = np.arange(TRACE['stride'], TRACE['cap'] + 1, TRACE['stride'])
                CURVES[(name, k)] = (ts, np.array([gio.recall_at(z['disc'], k, np.minimum(t, z['q_final_ndis'])).mean() for t in ts]))
            rows.append({'graph': name, 'k': k, 'split': split, 'queries': len(z['q_len']), 'checkpoints': len(z['ndis']),
                         'frac_capped': float(np.mean(z['q_end_reason'] == 1)),
                         'frac_exhausted': float(np.mean(z['q_end_reason'] == 0)),
                         'final_recall': float(np.mean(z['q_final_hit'] / k)),
                         'mean_final_ndis': float(z['q_final_ndis'].mean()),
                         f'oracle_reached': float(np.mean(~np.isnan(first))),
                         'oracle_median_ndis': float(np.nanmedian(first)) if (~np.isnan(first)).any() else np.nan,
                         'oracle_p95_ndis': float(np.nanpercentile(first, 95)) if (~np.isnan(first)).any() else np.nan,
                         'y128_mean': float(labels[128][0][labels[128][1]].mean()),
                         'y512_mean': float(labels[512][0][labels[512][1]].mean()),
                         'y128_masked': float(1 - labels[128][1].mean()), 'y512_masked': float(1 - labels[512][1].mean()),
                         'shard_MB': round(os.path.getsize(p) / 2**20, 1)})
trace_df = pd.DataFrame(rows)
trace_df.to_csv(f'{W3_RESULTS}/{PFX}trace_summary.csv', index=False)
print('total trace size on Drive: %.2f GB' % (trace_df['shard_MB'].sum() / 1024))
trace_df.round(4)
''')

code('''
fig, axes = plt.subplots(1, 3, figsize=(14, 4), dpi=120)
for ax, k in zip(axes, [1, 10, 100]):
    for name in GRAPHS:
        ts, r = CURVES[(name, k)]
        ax.plot(ts, r, color=COL[name], lw=2, label=f'{LABEL[name]} trace mean r(t)')
        s = FW[(name, 'val')].dropna(subset=[f'recall@{k}'])
        s = s[s['ndis'] <= TRACE['cap']]
        ax.plot(s['ndis'], s[f'recall@{k}'], color=COL[name], lw=0, marker='o', ms=4, mec='white', mew=0.8)
    ax.set_xscale('log', base=2)
    style(ax, f'k = {k} (validation)', 'base-layer distance evaluations', f'mean recall@{k}')
axes[0].legend(frameon=False, fontsize=8, loc='lower right')
fig.suptitle(f'Recall along the wide traces (lines) and fixed-width end points (dots), {DS_LABEL}',
             x=0.01, ha='left', color=INK, fontsize=12)
fig.tight_layout(); save(fig, 'trace_recall_vs_work'); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), dpi=120)
bins = np.arange(0, TRACE['cap'] + TRACE['stride'], TRACE['stride'] * 2)
for ax, k in zip(axes, [1, 10, 100]):
    for name in GRAPHS:
        f = ORACLE[(name, k, 'val')]
        ax.hist(f[~np.isnan(f)], bins=bins, histtype='step', lw=1.8, color=COL[name],
                label=f'{LABEL[name]} ({np.mean(np.isnan(f)):.1%} never)')
    style(ax, f'k = {k}: work to reach recall {TARGET[k]} (validation)', 'base-layer distance evaluations', 'queries')
    ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); save(fig, 'oracle_stop_distribution'); plt.show()
''')

md('''
## End of week 3
On Drive: Vamana and NSG graphs with metadata, CSR copies of all three graphs (`indexes/week3_csr/`), fixed-width per-query sweeps and trace shards for every graph, split and k (`traces/week3/{ds}/`), and tables and figures in `results/week3/` (GIST1M files prefixed `gist_`: `graphs.csv`, `fixed_width_*.csv`, `trace_summary.csv`, `stage_times.json`, PNG + PDF figures). Next (week 4): learned-tree and neural models on these traces.
''')

code('''
print(json.dumps(TIMES, indent=2))
print(sorted(f for f in os.listdir(W3_RESULTS) if f.startswith(PFX) or not PFX))
''')

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}, 'colab': {'provenance': []}},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'w3c{i:02d}'
    src = c['source']
    c['source'] = [l + '\n' for l in src.split('\n')[:-1]] + [src.split('\n')[-1]]
out = os.path.join(ROOT, 'week3_graphs_traces.ipynb')
json.dump(nb, open(out, 'w'), indent=1)
print('wrote', out, len(cells), 'cells')
