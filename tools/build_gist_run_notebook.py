"""Generates gist_run.ipynb (or dbpedia_run.ipynb, t2i_run.ipynb): one notebook that runs the week 3, 4 and 5
notebooks on GIST1M (or DBpedia-OpenAI-1M, Yandex Text-to-Image-1M).

Run from the repository root: python tools/build_gist_run_notebook.py [--ds gist|dbpedia|t2i]
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument('--ds', default='gist', choices=['gist', 'dbpedia', 't2i'])
DS = ap.parse_args().ds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []
def md(s): cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')})
def code(s): cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')})

md('''
<a href="https://colab.research.google.com/github/arrxy/graph-ann/blob/main/gist_run.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>
''')

md('''
# Learned early stopping on GIST1M: weeks 3 to 5 in one run

Repeats the SIFT1M study on GIST1M (960-d, distances ~7x as expensive) for HNSW, Vamana and NSG at k = 1, 10 and 100, to test whether learned stopping gives real wall-clock speedups where distances are expensive and k is small. This notebook does not hold any pipeline code: it runs the repository's own notebooks with [papermill](https://papermill.readthedocs.io), switched to GIST1M through environment variables, and saves each executed copy to Drive.

| Step | Notebook | Settings | Rough time |
|---|---|---|---|
| 1 | `week3_graphs_traces.ipynb` | `ANN_DS=gist`: Vamana + NSG builds (NSG README GIST1M settings), Li et al.'s HNSW index from week 2, fixed-width sweeps, traces with a 65,536-evaluation cap | 2 to 4 h (CPU-bound) |
| 2 | `week4_models.ipynb`, 4 runs | k = 100, 10, 1 with all 24 features; k = 100 without the two beam-width features (`nobeam`); pooled graphs, 20k train queries per graph, no transfer sets | ~45 to 75 min each (GPU) |
| 3 | `week5_evaluation.ipynb`, 2 runs | all features into `results/week5_gist/`; `nobeam` into `results/week5_gist_nobeam/` (live timing at k = 1, 10, 100) | ~30 to 60 min each |
| 4 | zip | GIST1M tables, figures and executed notebooks to `MyDrive/ann_project/runs/gist/gist_results.zip`, then downloaded | seconds |

**How to run.** Runtime type: a **GPU with High-RAM** (L4 or A100). Run the first cell and approve Drive, then **Runtime > Run all**. Keep the tab open; every step is resumable, so after a disconnect just run all again and finished stages are skipped. To save compute units you can run step 1 alone on a **CPU High-RAM** runtime (set `RUN = {'week3'}` in the settings cell), then switch to a GPU runtime and run all.

Progress: each step streams its notebook's output below as it runs, and the executed notebook is written to `MyDrive/ann_project/runs/gist/` while it runs.
''')

code('''
# Mount Google Drive first: approve the prompt, then Runtime > Run all.
import os
try:
    from google.colab import drive
    if not os.path.isdir('/content/drive/MyDrive'):
        drive.mount('/content/drive')
    print('Drive mounted:', os.path.isdir('/content/drive/MyDrive/ann_project'))
except ImportError:
    print('not in Colab: using $ANN_ROOT')
''')

md('''
## Settings
`BRANCH` is the repository branch whose notebooks are run. `RUN` selects the steps. `WEEK4_RUNS` lists the week-4 configurations as (k, feature set).
''')

code('''
import os, sys, json, time, glob, shutil, subprocess, zipfile
BRANCH = 'gist1m-learned-stopping'
RUN = {'week3', 'week4', 'week5'}
WEEK4_RUNS = [(100, 'all'), (10, 'all'), (1, 'all'), (100, 'nobeam')]
WEEK5_RUNS = ['all', 'nobeam']

try:
    import google.colab
    IN_COLAB = True
    ROOT, LOCAL = '/content/drive/MyDrive/ann_project', '/content'
    assert os.path.isdir(ROOT), 'run the Drive mount cell first'
    REPO = f'{LOCAL}/graph-ann'
    if os.path.isdir(REPO):
        subprocess.run(f'cd {REPO} && git fetch -q origin {BRANCH} && git checkout -q -B {BRANCH} FETCH_HEAD', shell=True, check=True)
    else:
        subprocess.run(['git', 'clone', '-q', '-b', BRANCH, 'https://github.com/arrxy/graph-ann', REPO], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'papermill'], check=True)
except ImportError:                       # local smoke test: $ANN_ROOT data, this checkout's notebooks
    IN_COLAB = False
    ROOT = os.environ.get('ANN_ROOT', os.path.abspath('ann_project'))
    LOCAL = os.environ.get('ANN_LOCAL', f'{ROOT}/_local')
    REPO = os.environ.get('ANN_REPO', os.path.abspath('.'))
RUNS = f'{ROOT}/runs/gist'
os.makedirs(RUNS, exist_ok=True); os.makedirs(LOCAL, exist_ok=True)
SHA = subprocess.run(['git', '-C', REPO, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
print('repo', REPO, '@', SHA, '| Drive', ROOT, '| steps', sorted(RUN))
need = [f'{ROOT}/data/gist/base.npy', f'{ROOT}/splits/gist_splits.json', f'{ROOT}/gt/gist/test_I.npy']
missing = [p for p in need if not os.path.exists(p)]
assert not missing, f'GIST1M week-1 artifacts missing: {missing}'
print('GPU:', subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True,
                             capture_output=True, text=True).stdout.strip() or 'none',
      '| CPU cores:', os.cpu_count(),
      '| RAM: %.0f GB' % (os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30))
''')

code('''
LOG = f'{RUNS}/run_log.json'
RUN_LOG = json.load(open(LOG)) if os.path.exists(LOG) else []

def run_notebook(nb, tag, env):
    """Runs REPO/nb with papermill and the given environment, streaming its output; the executed copy goes to
    runs/gist/{tag}.ipynb on Drive (written while it runs). Raises if a cell fails."""
    out = f'{RUNS}/{tag}.ipynb'
    full_env = {**os.environ, 'ANN_DS': 'gist', **env}
    print(f'===== {tag}: {nb} with {env}', flush=True)
    t = time.time()
    p = subprocess.Popen([sys.executable, '-m', 'papermill', f'{REPO}/{nb}', out, '-k', 'python3', '--log-output',
                          '--progress-bar', '--cwd', REPO], env=full_env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
    rc = p.wait(); mins = (time.time() - t) / 60
    RUN_LOG.append({'tag': tag, 'notebook': nb, 'env': env, 'minutes': round(mins, 1), 'ok': rc == 0,
                    'repo_sha': SHA, 'finished': time.strftime('%Y-%m-%d %H:%M:%S')})
    json.dump(RUN_LOG, open(LOG, 'w'), indent=1)
    if rc != 0:
        raise RuntimeError(f'{tag} failed after {mins:.0f} min; the executed notebook with the error is {out}')
    print(f'===== {tag}: done in {mins:.0f} min', flush=True)
''')

md('''
## Step 1. Week 3 on GIST1M: graphs, fixed-width baselines, traces
''')

code('''
if 'week3' in RUN:
    run_notebook('week3_graphs_traces.ipynb', 'week3_gist', {})
''')

md('''
## Step 2. Week 4 on GIST1M: stopping models
''')

code('''
if 'week4' in RUN:
    import torch
    if not torch.cuda.is_available():
        print('WARNING: no GPU; the Transformer teacher will be very slow on CPU')
    for k, fs in WEEK4_RUNS:
        tag = f'week4_gist_k{k}' + ('' if fs == 'all' else f'_{fs}')
        run_notebook('week4_models.ipynb', tag, {'ANN_K': str(k), 'ANN_FEATURES': fs, 'W4_TRANSFER': '0'})
''')

md('''
## Step 3. Week 5 on GIST1M: held-out evaluation and live latency
''')

code('''
if 'week5' in RUN:
    for fs in WEEK5_RUNS:
        tag = 'week5_gist' + ('' if fs == 'all' else f'_{fs}')
        run_notebook('week5_evaluation.ipynb', tag, {'ANN_FEATURES': fs})
''')

md('''
## Step 4. Collect the results
Everything the report needs from this run, in one zip: GIST1M files from `results/week3/` and `results/week4/`, the two week-5 folders and the executed notebooks. Download it (and nothing else) to `~/Downloads`.
''')

code('''
ZIP = f'{LOCAL}/gist_results.zip'
pats = ['results/week3/gist_*', 'results/week4/gist_*', 'results/week5_gist/*', 'results/week5_gist_nobeam/*',
        'runs/gist/*.ipynb', 'runs/gist/run_log.json']
n = 0
with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED) as z:
    for pat in pats:
        for f in sorted(glob.glob(f'{ROOT}/{pat}')):
            if os.path.isfile(f):
                z.write(f, os.path.relpath(f, ROOT)); n += 1
shutil.copy(ZIP, f'{RUNS}/gist_results.zip')
print(f'{n} files, {os.path.getsize(ZIP) / 2**20:.1f} MB -> {RUNS}/gist_results.zip')
for r in RUN_LOG:
    print(f"{r['tag']:24s} {r['minutes']:7.1f} min  {'ok' if r['ok'] else 'FAILED'}")
if IN_COLAB:
    from google.colab import files
    files.download(ZIP)
''')

if DS == 'dbpedia':
    INTRO = '''
# Learned early stopping on DBpedia-OpenAI-1M: weeks 3 to 5 in one run

Repeats the SIFT1M and GIST1M study on 949k DBpedia entity embeddings from OpenAI text-embedding-ada-002 (1,536-d, distances ~1.6x a GIST1M one and ~12x a SIFT1M one), the kind of vectors a RAG system searches, for HNSW, Vamana and NSG at k = 1, 10 and 100. The vectors are cosine vectors; `tools/prepare_dbpedia_data.py` normalizes them, so squared L2 (2 - 2 cos) gives the cosine neighbours everywhere. This notebook does not hold any pipeline code: it runs the repository's own notebooks with [papermill](https://papermill.readthedocs.io), switched to DBpedia through environment variables, and saves each executed copy.

| Step | Notebook | Settings | Rough time (Lambda 1x A10, 30 vCPU) |
|---|---|---|---|
| 1 | `week3_graphs_traces.ipynb` | `ANN_DS=dbpedia`: HNSW (current Faiss), Vamana, NSG (GIST1M settings on the exact 200-NN graph), fixed-width sweeps, traces with a 65,536-evaluation cap | 1 to 2 h |
| 2 | `week4_models.ipynb`, 3 runs | k = 10, 1, 100 with all 24 features; pooled graphs, 40k train queries per graph on Lambda (20k on Colab), no transfer sets | ~45 to 60 min each (GPU) |
| 3 | `week5_evaluation.ipynb` | all features into `results/week5_dbpedia/` (live timing at k = 1, 10, 100) | ~45 to 75 min |
| 4 | zip | DBpedia tables, figures and executed notebooks to `ann_project/runs/dbpedia/dbpedia_results.zip` | seconds |

**How to run.** On Lambda: `tools/lambda_dbpedia.sh` (data preparation, then this notebook). On Colab, a GPU with High-RAM after `tools/prepare_dbpedia_data.py --root /content/drive/MyDrive/ann_project`. Every step is resumable: rerun and finished stages are skipped.
'''
    i = next(j for j, c in enumerate(cells) if c['source'].startswith('# Learned early stopping on GIST1M'))
    cells[i]['source'] = INTRO.strip('\n')
    REPL = [('gist_run.ipynb', 'dbpedia_run.ipynb'), ("BRANCH = 'gist1m-learned-stopping'", "BRANCH = 'dbpedia-learned-stopping'"),
            ("WEEK4_RUNS = [(100, 'all'), (10, 'all'), (1, 'all'), (100, 'nobeam')]", "WEEK4_RUNS = [(10, 'all'), (1, 'all'), (100, 'all')]"),
            ("WEEK5_RUNS = ['all', 'nobeam']", "WEEK5_RUNS = ['all']"),
            ('GIST1M', 'DBpedia'), ('gist', 'dbpedia')]
    for c in cells:
        if c is cells[i]: continue
        for x, y in REPL:
            c['source'] = c['source'].replace(x, y)

if DS == 't2i':
    INTRO = '''
# Learned early stopping under query-distribution shift: Yandex Text-to-Image, weeks 3 to 5 in one run

Tests the hypothesis that learned stopping gains most when queries come from a different distribution than the data. The base is the first 1M image embeddings (200-d, Se-ResNeXt-101) of Yandex Text-to-Image-1B; the queries are **text** embeddings (DSSM) from the same benchmark: 50k train/val/cal queries from its learn set and 1k test queries from its public query set. Text queries sit far from the image manifold, so per-query search difficulty is much more uneven than on SIFT1M or GIST1M, where queries and base come from one distribution. HNSW, Vamana and NSG at k = 1, 10 and 100.

**Metric.** T2I is an inner-product benchmark and its vectors are not unit-norm, so normalizing them would change the answer. `tools/prepare_t2i_data.py` instead applies the exact MIPS-to-L2 reduction (base x -> [x, sqrt(M^2 - |x|^2)] / M, M = largest base norm; query q -> [q/|q|, 0]; both unit vectors in 201-d), after which squared L2 = 2 - 2 q.x/(|q| M): every L2 component returns exactly the inner-product neighbours. This notebook holds no pipeline code: it runs the repository's notebooks with [papermill](https://papermill.readthedocs.io), switched to T2I through environment variables.

| Step | Notebook | Settings | Rough time (Lambda 1x A10, 30 vCPU) |
|---|---|---|---|
| 1 | `week3_graphs_traces.ipynb` | `ANN_DS=t2i`: HNSW (current Faiss), Vamana, NSG (GIST1M settings on the exact 200-NN graph), fixed-width sweeps, traces with a 65,536-evaluation cap | 45 to 90 min |
| 2 | `week4_models.ipynb`, 3 runs | k = 10, 1, 100 with all 24 features; pooled graphs, 40k train queries per graph on Lambda, no transfer sets | ~40 to 60 min each (GPU) |
| 3 | `week5_evaluation.ipynb` | all features into `results/week5_t2i/` (live timing at k = 1, 10, 100) | ~30 to 60 min |
| 4 | zip | T2I tables, figures and executed notebooks to `ann_project/runs/t2i/t2i_results.zip` | seconds |

**How to run.** On Lambda: `tools/lambda_t2i.sh` (data preparation, then this notebook). Every step is resumable: rerun and finished stages are skipped.
'''
    i = next(j for j, c in enumerate(cells) if c['source'].startswith('# Learned early stopping on GIST1M'))
    cells[i]['source'] = INTRO.strip('\n')
    REPL = [('gist_run.ipynb', 't2i_run.ipynb'), ("BRANCH = 'gist1m-learned-stopping'", "BRANCH = 't2i-learned-stopping'"),
            ("WEEK4_RUNS = [(100, 'all'), (10, 'all'), (1, 'all'), (100, 'nobeam')]", "WEEK4_RUNS = [(10, 'all'), (1, 'all'), (100, 'all')]"),
            ("WEEK5_RUNS = ['all', 'nobeam']", "WEEK5_RUNS = ['all']"),
            ('GIST1M', 'T2I'), ('gist', 't2i')]
    for c in cells:
        if c is cells[i]: continue
        for x, y in REPL:
            c['source'] = c['source'].replace(x, y)

nb = {'cells': cells,
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   'language_info': {'name': 'python'}, 'colab': {'provenance': []}, 'accelerator': 'GPU'},
      'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']):
    c['id'] = f'gr{i:02d}'
    src = c['source']
    c['source'] = [l + '\n' for l in src.split('\n')[:-1]] + [src.split('\n')[-1]]
out = os.path.join(ROOT, f'{DS}_run.ipynb')
json.dump(nb, open(out, 'w'), indent=1)
print('wrote', out, len(cells), 'cells')
