"""Cross-dataset transfer: run the SIFT1M-trained k=100 stopping MLPs on GIST1M traces, without retraining.

Two variants, written as week-4-style model folders so week5_evaluation.ipynb can evaluate them
(ANN_DS=gist ANN_KS=100 ANN_FEATURES=xsift | xsift_renorm):

  xsift         the SIFT1M model unchanged, SIFT1M feature normalisation included.
  xsift_renorm  the same weights, but the feature mean/std recomputed on GIST1M training-query traces
                (unlabelled: needs searches on the new dataset, no ground truth and no training).

For each variant and model (mlp_distilled, mlp_sup; pooled training set) it writes
  models/gist/k100_{variant}/{model}/pooled/preds_{graph}_{split}.npy   (val, cal, test)
  models/gist/k100_{variant}/{model}/pooled/mlp.bin, meta.json          (mlp.bin drives the live C++ search)
and into results/transfer_sift_gist/:
  frozen.csv          SIFT1M thresholds used as is on GIST1M test queries (no GIST labels at all)
  feature_shift.csv   per feature: SIFT1M vs GIST1M mean/std after the transform, shift in SIFT std units
  sources.json        where the SIFT models came from

Predictions use the mlp.bin forward pass (same arithmetic as src/mlp_student.hpp), so replay and live agree.

  python tools/transfer_sift_to_gist.py --root ~/ann_project              # SIFT models from Hugging Face
  python tools/transfer_sift_to_gist.py --root R --sift-models DIR         # local copy of .../sift/k100
"""
import argparse, glob, json, os, shutil
import numpy as np, pandas as pd

GRAPHS = ['hnsw', 'vamana', 'nsg']
MODELS = ['mlp_distilled', 'mlp_sup']
SPLITS = ['val', 'cal', 'test']
K = 100
TARGETS = ['0.95', '0.99']
FEATURES = ['ndis', 'n_expansions', 'frontier_size', 'evals_since_change', 'k', 'r_d1', 'r_dq1', 'r_dq2', 'r_dq3',
            'r_frontier_min', 'r_entry', 'd_k', 'd_entry', 'n_insertions', 'evals_per_expansion', 'dk_change_l1',
            'dk_change_l2', 'dk_change_l4', 'turnover_l1', 'turnover_l2', 'turnover_l4', 'missing_l1', 'missing_l2',
            'missing_l4']
OFF_MEAN, OFF_INV = 4 + 4 * 5 + 4 * 24, 4 + 4 * 5 + 4 * 24 + 4 * 24      # byte offsets of mean and inv_std in mlp.bin


def read_mlp(path):
    b = open(path, 'rb').read()
    assert b[:4] == b'MLPS', path
    hdr = np.frombuffer(b, np.int32, 5, 4)
    assert list(hdr) == [1, 24, 32, 16, 2], hdr
    o = 24
    def take(dt, n):
        nonlocal o
        a = np.frombuffer(b, dt, n, o).copy(); o += 4 * n; return a
    m = {'transform': take(np.int32, 24), 'mean': take(np.float32, 24), 'inv_std': take(np.float32, 24),
         'W1': take(np.float32, 32 * 24).reshape(32, 24), 'b1': take(np.float32, 32),
         'W2': take(np.float32, 16 * 32).reshape(16, 32), 'b2': take(np.float32, 16),
         'W3': take(np.float32, 2 * 16).reshape(2, 16), 'b3': take(np.float32, 2), 'hz': take(np.float32, 2)}
    assert o == len(b), (o, len(b))
    return m


def write_mlp(src, dst, mean=None, inv_std=None):
    b = bytearray(open(src, 'rb').read())
    if mean is not None:
        b[OFF_MEAN:OFF_MEAN + 96] = np.asarray(mean, np.float32).tobytes()
        b[OFF_INV:OFF_INV + 96] = np.asarray(inv_std, np.float32).tobytes()
    open(dst, 'wb').write(bytes(b))


def transform(F, codes):
    X = F.astype(np.float32).copy()
    for i, c in enumerate(codes):
        if c == 1: X[:, i] = np.log1p(np.maximum(X[:, i], 0))
        elif c == 2: X[:, i] = np.log(np.clip(X[:, i], 1e-6, 1e6))
    return X


def forward(m, F, mean=None, inv_std=None):
    mean = m['mean'] if mean is None else mean
    inv_std = m['inv_std'] if inv_std is None else inv_std
    out = np.empty((len(F), 2), np.float32)
    for s in range(0, len(F), 1 << 20):
        x = (transform(F[s:s + (1 << 20)], m['transform']) - mean) * inv_std
        a = np.maximum(x @ m['W1'].T + m['b1'], 0)
        a = np.maximum(a @ m['W2'].T + m['b2'], 0)
        out[s:s + len(x)] = 1 / (1 + np.exp(-(a @ m['W3'].T + m['b3'])))
    return out


def fetch_sift(args):
    if args.sift_models:
        return os.path.expanduser(args.sift_models), {'source': 'local', 'path': args.sift_models}
    from huggingface_hub import snapshot_download
    d = snapshot_download(args.hf_repo, allow_patterns=[f'sift/k100/{m}/pooled/*' for m in MODELS] + ['sift/k100/calib*.json'],
                          ignore_patterns=['*.npy'])
    return f'{d}/sift/k100', {'source': 'huggingface', 'repo': args.hf_repo, 'local': d}


def load_thresholds(sdir):
    cands = sorted(glob.glob(f'{sdir}/calib*.json'), key=len)
    for p in cands:
        c = json.load(open(p))
        if 'pooled' in c.get('thresholds', {}):
            return c['thresholds']['pooled'], os.path.basename(p)
    raise FileNotFoundError(f'no calib*.json with pooled thresholds in {sdir}')


def frozen_replay(z, P, hz, tau, fw):
    """SIFT tau on GIST test: stop at the first checkpoint with k results where max_H yhat_H / H <= tau."""
    q_start, q_len = z['q_start'].astype(np.int64), z['q_len'].astype(np.int64)
    n_res, n_hit, ndis = z['n_res'], z['n_hit'].astype(np.float64), z['ndis'].astype(np.float64)
    score = (P / hz).max(1)
    stop = (n_res >= K) & (score <= tau)
    rec, work, by_rule = z['q_final_hit'] / K, z['q_final_ndis'].astype(np.float64), np.zeros(len(q_len), bool)
    rec = rec.astype(np.float64).copy()
    for q in np.flatnonzero(q_len > 0):
        s = q_start[q]; hit = np.flatnonzero(stop[s:s + q_len[q]])
        if len(hit):
            i = s + hit[0]; rec[q], work[q], by_rule[q] = n_hit[i] / K, ndis[i], True
    r, w = rec.mean(), work.mean()
    row = {'recall': r, 'ndis': w, 'stopped_by_rule': by_rule.mean()}
    if fw is not None:
        f = fw.sort_values('recall')
        row['fw_ndis_at_recall'] = float(np.exp(np.interp(r, f.recall, np.log(f.ndis)))) if f.recall.min() <= r <= f.recall.max() else np.nan
        row['ndis_vs_fw_matched'] = w / row['fw_ndis_at_recall']
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.environ.get('ANN_ROOT', os.path.expanduser('~/ann_project')))
    ap.add_argument('--sift-models', default=None, help='local copy of models/sift/k100 (skips the HF download)')
    ap.add_argument('--hf-repo', default='ar10067/graph-ann-learned-stopping')
    ap.add_argument('--ds', default='gist')
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    sdir, src = fetch_sift(a)
    TH, calib_name = load_thresholds(sdir)
    out = f'{root}/results/transfer_sift_{a.ds}'; os.makedirs(out, exist_ok=True)
    trace = lambda g, s: np.load(f'{root}/traces/week3/{a.ds}/{g}/k{K}/{s}.npz')

    m0 = read_mlp(f'{sdir}/{MODELS[0]}/pooled/mlp.bin')
    codes = m0['transform']
    # GIST normalisation from unlabelled training-query traces of all three graphs (pooled, like week 4)
    s1 = np.zeros(24); s2 = np.zeros(24); n = 0
    for g in GRAPHS:
        X = transform(trace(g, 'train')['feats'], codes).astype(np.float64)
        s1 += X.sum(0); s2 += (X ** 2).sum(0); n += len(X)
    g_mean = s1 / n; g_std = np.sqrt(np.maximum(s2 / n - g_mean ** 2, 0))
    print(f'GIST train-trace rows for normalisation: {n:,}')

    shift = []
    for i, f in enumerate(FEATURES):
        s_std = 1 / m0['inv_std'][i] if m0['inv_std'][i] > 0 else np.inf
        shift.append({'feature': f, 'transform': int(codes[i]), 'sift_mean': m0['mean'][i], 'sift_std': s_std,
                      'gist_mean': g_mean[i], 'gist_std': g_std[i], 'shift_in_sift_std': (g_mean[i] - m0['mean'][i]) / s_std,
                      'std_ratio': g_std[i] / s_std})
    pd.DataFrame(shift).to_csv(f'{out}/feature_shift.csv', index=False)
    print(pd.DataFrame(shift)[['feature', 'sift_mean', 'gist_mean', 'shift_in_sift_std', 'std_ratio']].round(2).to_string(index=False))

    fws = {}
    for g in GRAPHS:
        p = f'{root}/results/week3/{a.ds}_fixed_width_{g}_test.csv'
        if os.path.exists(p):
            b = pd.read_csv(p); fws[g] = pd.DataFrame({'recall': b[f'recall@{K}'], 'ndis': b.ndis}).dropna()

    rows = []
    for variant in ['xsift', 'xsift_renorm']:
        for m in MODELS:
            sm = f'{sdir}/{m}/pooled'
            M = read_mlp(f'{sm}/mlp.bin')
            if variant == 'xsift':
                mean, inv = M['mean'], M['inv_std']
            else:
                # keep SIFT stats where the feature is (near) constant on GIST (k) or was dropped (inv_std 0)
                keep = (g_std < 1e-3) | (M['inv_std'] == 0)
                mean = np.where(keep, M['mean'], g_mean).astype(np.float32)
                inv = np.where(keep, M['inv_std'], 1 / np.maximum(g_std, 1e-12)).astype(np.float32)
            md = f'{root}/models/{a.ds}/k{K}_{variant}/{m}/pooled'; os.makedirs(md, exist_ok=True)
            write_mlp(f'{sm}/mlp.bin', f'{md}/mlp.bin', None if variant == 'xsift' else mean, None if variant == 'xsift' else inv)
            chk = read_mlp(f'{md}/mlp.bin'); assert np.allclose(chk['mean'], mean) and np.allclose(chk['inv_std'], inv)
            json.dump({'horizons': [int(h) for h in M['hz']], 'transfer': {'from': 'sift/k100', 'variant': variant, **src}},
                      open(f'{md}/meta.json', 'w'), indent=1)
            for f in ['config.json']:
                if os.path.exists(f'{sm}/{f}'): shutil.copy(f'{sm}/{f}', f'{md}/sift_{f}')
            for g in GRAPHS:
                for s in SPLITS:
                    z = trace(g, s)
                    P = forward(M, z['feats'], mean, inv)
                    np.save(f'{md}/preds_{g}_{s}.npy', P)
                    if s != 'test': continue
                    for t in TARGETS:
                        tau = TH.get(f'{m}_2h', {}).get(g, {}).get(t, {}).get('tau')
                        if tau is None: continue
                        r = frozen_replay(z, P, M['hz'], float(tau), fws.get(g))
                        rows.append({'variant': variant, 'model': m, 'graph': g, 'target': float(t), 'sift_tau': float(tau), **r})
            print(f'{variant} {m}: predictions written to {md}')
    fr = pd.DataFrame(rows)
    fr.to_csv(f'{out}/frozen.csv', index=False)
    json.dump({**src, 'calib_file': calib_name, 'gist_norm_rows': int(n)}, open(f'{out}/sources.json', 'w'), indent=1)
    with pd.option_context('display.width', 200):
        print(fr.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
