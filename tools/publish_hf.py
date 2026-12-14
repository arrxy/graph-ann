"""Upload the stopping models to a Hugging Face model repo, one folder per dataset and k: {ds}/k{k}[_variant]/...

Uploads weights and configs only (teacher.pt, mlp.pt, mlp.bin, LightGBM model*.txt, config.json, calib*.json,
meta.json), plus hf/README.md (model card), hf/modeling.py, src/mlp_student.hpp, docs and the result tables
(results/week4 -> results/, the week-5 / transfer / difficulty-spread folders -> results/<folder>/).
Prediction arrays (preds_*.npy, oof_*.npy), training logs and per-query latency dumps are skipped.

Models root layout (as written by week4_models.ipynb and tools/transfer_sift_to_gist.py):
    {root}/gist/k1, gist/k10, gist/k100, gist/k100_nobeam, gist/k100_xsift, gist/k100_xsift_renorm,
    {root}/dbpedia/k1 ... k100, {root}/t2i/k1 ... k100, {root}/sift/k100

GIST1M, DBpedia and T2I models (any machine with the models dir, after `hf auth login` with a write token):
    python tools/publish_hf.py --repo ar10067/graph-ann-learned-stopping --root ~/models --sets gist dbpedia t2i --dry-run
    python tools/publish_hf.py --repo ar10067/graph-ann-learned-stopping --root ~/models --sets gist dbpedia t2i

SIFT1M k=100 from Colab (Drive mounted, huggingface_hub.notebook_login()), as in the first release:
    python tools/publish_hf.py --repo ar10067/graph-ann-learned-stopping --models /content/drive/MyDrive/ann_project/models/sift/k100
"""
import argparse
import fnmatch
import os

# matched against the path relative to a set dir (huggingface_hub's allow_patterns semantics; '*' spans '/')
WEIGHTS = ['*.pt', '*mlp.bin', '*model*.txt', '*config.json', '*calib*.json', '*meta.json']
EXTRA = {                       # repo file -> path in the HF repo
    'hf/README.md': 'README.md',
    'hf/modeling.py': 'modeling.py',
    'src/mlp_student.hpp': 'cpp/mlp_student.hpp',
    'src/mlp_bench.cpp': 'cpp/mlp_bench.cpp',
    'docs/trace_schema.md': 'docs/trace_schema.md',
    'docs/week4_models.md': 'docs/week4_models.md',
}
# results folder in the GitHub repo -> folder in the HF repo; only small tables, figures and READMEs
RESULTS = {'results/week4': 'results'}
RESULTS.update({f'results/{d}': f'results/{d}' for d in [
    'week5', 'week5_gist', 'week5_gist_nobeam', 'week5_gist_xsift', 'week5_gist_xsift_renorm',
    'week5_dbpedia', 'week5_t2i', 'transfer_sift_gist', 'difficulty_spread']})
RESULT_PATTERNS = ['*.csv', '*.json', '*.png', '*.md']


def find_sets(root, prefixes):
    """Set dirs ({ds}/{kdir}) under root, filtered by prefixes such as 'gist' or 'gist/k100_xsift'."""
    out = []
    for ds in sorted(os.listdir(root)):
        if not os.path.isdir(os.path.join(root, ds)):
            continue
        for kd in sorted(os.listdir(os.path.join(root, ds))):
            s = f'{ds}/{kd}'
            if os.path.isdir(os.path.join(root, s)) and (not prefixes or any(s == p or ds == p for p in prefixes)):
                out.append(s)
    return out


def selected(set_dir):
    out = []
    for dp, _, fs in os.walk(set_dir):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), set_dir)
            if any(fnmatch.fnmatch(rel, p) for p in WEIGHTS):
                out.append(rel)
    return sorted(out)


def result_files(here):
    out = []
    for src, dst in RESULTS.items():
        d = os.path.join(here, src)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if os.path.isfile(os.path.join(d, f)) and any(fnmatch.fnmatch(f, p) for p in RESULT_PATTERNS):
                out.append((f'{src}/{f}', f'{dst}/{f}'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--root', help='models root holding {ds}/k{k}*/ folders')
    ap.add_argument('--sets', nargs='*', default=[],
                    help="datasets or set dirs under --root, e.g. gist dbpedia t2i or gist/k100_xsift (default: all)")
    ap.add_argument('--models', help='one set dir, e.g. .../models/sift/k100 (repo path = its last two parts)')
    ap.add_argument('--private', action='store_true')
    ap.add_argument('--no-results', action='store_true', help='upload only the models, not card/code/results')
    ap.add_argument('--skip-models', action='store_true', help='upload only card/code/results (models already there)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if a.models:
        m = os.path.abspath(os.path.expanduser(a.models)).rstrip('/')
        a.root, a.sets = os.path.dirname(os.path.dirname(m)), ['/'.join(m.split('/')[-2:])]
    if not a.root:
        a.root = '/content/drive/MyDrive/ann_project/models'
    a.root = os.path.abspath(os.path.expanduser(a.root))
    sets = find_sets(a.root, a.sets)
    if not sets:
        raise SystemExit(f'no set dirs under {a.root} match {a.sets}')

    patterns, total, n = [], 0, 0
    for s in sets:
        files = selected(os.path.join(a.root, s))
        size = sum(os.path.getsize(os.path.join(a.root, s, f)) for f in files)
        total, n = total + size, n + len(files)
        models = sorted({f.split('/')[0] for f in files if '/' in f})
        print(f'{s:24s} {len(files):4d} files {size / 1e6:7.2f} MB  {" ".join(models)}')
        patterns += [f'{s}/{p}' for p in WEIGHTS]
    res = [] if a.no_results else result_files(here)
    rsize = sum(os.path.getsize(os.path.join(here, s)) for s, _ in res)
    print(f'{n} model files, {total / 1e6:.1f} MB in {len(sets)} sets'
          + ('' if a.no_results else f'; + {len(EXTRA)} card/code files, {len(res)} result files ({rsize / 1e6:.1f} MB)'))
    if a.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type='model', private=a.private, exist_ok=True)
    if not a.skip_models:
        api.upload_folder(repo_id=a.repo, folder_path=a.root, allow_patterns=patterns,
                          commit_message=f'Stopping models ({", ".join(sets)}): weights, configs, calibration')
    if not a.no_results:
        ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=os.path.join(here, src))
               for src, dst in list(EXTRA.items()) + res]
        api.create_commit(repo_id=a.repo, operations=ops,
                          commit_message='Model card, loading code, C++ student, docs, result tables')
    print(f'done: https://huggingface.co/{a.repo}')


if __name__ == '__main__':
    main()
