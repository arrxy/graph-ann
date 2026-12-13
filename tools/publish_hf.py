"""Upload the week-4 stopping models from Drive to a Hugging Face model repo.

Uploads weights and configs only (teacher.pt, mlp.pt, mlp.bin, LightGBM model*.txt, config.json, calib*.json),
plus hf/README.md (model card), hf/modeling.py, src/mlp_student.hpp, docs and the week-4 results tables.
Prediction arrays (preds_*.npy, oof_*.npy) are skipped: they are large and only line up with the Drive traces.

Run in Colab after mounting Drive and logging in (huggingface_hub.notebook_login()):
    python tools/publish_hf.py --repo ar10067/graph-ann-learned-stopping --dry-run
    python tools/publish_hf.py --repo ar10067/graph-ann-learned-stopping

GIST1M models (any machine, after `huggingface-cli login`): pass the models dir; the repo path is its last two parts.
    python tools/publish_hf.py --repo ar10067/graph-ann-learned-stopping --models ~/ann_project/models/gist/k100
"""
import argparse
import fnmatch
import os

# matched against the path relative to the models dir (huggingface_hub's allow_patterns semantics; '*' spans '/')
WEIGHTS = ['*.pt', '*mlp.bin', '*model*.txt', '*config.json', '*calib*.json']
EXTRA = {                       # repo file -> path in the HF repo
    'hf/README.md': 'README.md',
    'hf/modeling.py': 'modeling.py',
    'src/mlp_student.hpp': 'cpp/mlp_student.hpp',
    'src/mlp_bench.cpp': 'cpp/mlp_bench.cpp',
    'docs/trace_schema.md': 'docs/trace_schema.md',
    'docs/week4_models.md': 'docs/week4_models.md',
}


def selected(models_dir):
    out = []
    for dp, _, fs in os.walk(models_dir):
        for f in fs:
            rel = os.path.relpath(os.path.join(dp, f), models_dir)
            if any(fnmatch.fnmatch(rel, p) for p in WEIGHTS):
                out.append(rel)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', required=True)
    ap.add_argument('--models', default='/content/drive/MyDrive/ann_project/models/sift/k100')
    ap.add_argument('--path-in-repo', default=None, help='default: last two parts of --models, e.g. gist/k1')
    ap.add_argument('--private', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    a.models = os.path.abspath(os.path.expanduser(a.models))
    dest = a.path_in_repo or '/'.join(a.models.rstrip('/').split('/')[-2:])

    files = selected(a.models)
    total = sum(os.path.getsize(os.path.join(a.models, f)) for f in files)
    for f in files:
        print(f'{os.path.getsize(os.path.join(a.models, f)) / 1e6:9.3f} MB  {dest}/{f}')
    print(f'{len(files)} model files, {total / 1e6:.1f} MB (+ {len(EXTRA)} card/code files + results/week4)')
    if a.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type='model', private=a.private, exist_ok=True)
    api.upload_folder(repo_id=a.repo, folder_path=a.models, path_in_repo=dest, allow_patterns=WEIGHTS,
                      commit_message=f'Stopping models ({dest}): weights, configs, calibration')
    api.upload_folder(repo_id=a.repo, folder_path=os.path.join(here, 'results/week4'), path_in_repo='results',
                      allow_patterns=['*.csv', '*.json', '*.png'], commit_message='Week-4 results tables and figures')
    ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=os.path.join(here, src)) for src, dst in EXTRA.items()]
    api.create_commit(repo_id=a.repo, operations=ops, commit_message='Model card, loading code, C++ student, docs')
    print(f'done: https://huggingface.co/{a.repo}')


if __name__ == '__main__':
    main()
