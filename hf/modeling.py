"""Load the week-4 stopping models published on Hugging Face (same definitions as week4_models.ipynb).

    from huggingface_hub import snapshot_download
    root = snapshot_download('ar10067/graph-ann-learned-stopping')
    mlp = load_mlp(f'{root}/gist/k10/mlp_distilled/pooled')     # {ds}/k{k}/{model}/{train_set}
    y = mlp.predict_raw(raw_feats)          # raw_feats: float32 [B, 24] in docs/trace_schema.md order

Folders with only mlp.bin (gist/k100_xsift*, the SIFT1M weights with SIFT or GIST normalisation) load the same way.
"""
import json
import os
import numpy as np
import torch
from torch import nn

HORIZONS = (128, 512)


def transform(F, codes):
    """0 identity, 1 log1p(max(x, 0)), 2 log(clamp(x, 1e-6, 1e6)); same codes as the C++ student."""
    X = np.asarray(F, np.float32).copy()
    for j, c in enumerate(codes):
        if c == 1: X[..., j] = np.log1p(np.maximum(X[..., j], 0))
        elif c == 2: X[..., j] = np.log(np.clip(X[..., j], 1e-6, 1e6))
    return X


class _Norm:
    def _set_norm(self, norm):
        self.codes, self.mean, self.std = norm['transform'], np.float32(norm['mean']), np.float32(norm['std'])

    def prep(self, raw):
        return (transform(raw, self.codes) - self.mean) / self.std


class MLP(nn.Module, _Norm):
    """24 -> 32 -> 16 -> 2, sigmoid outputs: predicted y_128, y_512 (fraction of the k true neighbours newly found)."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):            # x [B, 24], transformed + normalised
        return torch.sigmoid(self.net(x))

    @torch.no_grad()
    def predict_raw(self, raw):      # raw [B, 24]
        return self(torch.from_numpy(self.prep(raw))).numpy()


class Teacher(nn.Module, _Norm):
    """Transformer over the last `ctx` checkpoints of one query (oldest first)."""
    def __init__(self, layers=4, d_model=128, heads=4, ff=256, ctx=8, dropout=0.1):
        super().__init__()
        self.ctx = ctx
        self.inp = nn.Linear(24, d_model)
        self.pos = nn.Parameter(torch.zeros(ctx, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model); self.head = nn.Linear(d_model, 2)

    def forward(self, x, pad):       # x [B, ctx, 24]; pad [B, ctx] True = missing (zero those rows of x)
        h = self.enc(self.inp(x) + self.pos, src_key_padding_mask=pad)
        return torch.sigmoid(self.head(self.norm(h[:, -1])))

    @torch.no_grad()
    def predict_history(self, raw_hist):
        """raw_hist: float32 [n, 24], one query's checkpoints so far (oldest first). Returns [2] for the newest."""
        X = self.prep(raw_hist)[-self.ctx:]
        x = np.zeros((1, self.ctx, 24), np.float32); pad = np.ones((1, self.ctx), bool)
        x[0, -len(X):] = X; pad[0, -len(X):] = False
        return self(torch.from_numpy(x), torch.from_numpy(pad))[0].numpy()


def load_mlp_bin(path):
    """Load the packed C++ format (cpp/mlp_student.hpp): weights plus transform codes, mean and 1/std."""
    b = open(path, 'rb').read()
    assert b[:4] == b'MLPS', path
    ver, n_in, h1, h2, n_out = np.frombuffer(b, np.int32, 5, 4)
    assert (ver, n_in, h1, h2, n_out) == (1, 24, 32, 16, 2), path
    off = 24
    codes = np.frombuffer(b, np.int32, n_in, off).tolist(); off += 4 * n_in
    f = np.frombuffer(b, np.float32, offset=off)
    sizes = [n_in, n_in, h1 * n_in, h1, h2 * h1, h2, n_out * h2, n_out, n_out]
    parts, i = [], 0
    for n in sizes:
        parts.append(f[i:i + n].copy()); i += n
    assert i == len(f), path
    mean, inv_std, W1, b1, W2, b2, W3, b3, _ = parts
    m = MLP()
    for lin, W, bias, shape in [(m.net[0], W1, b1, (h1, n_in)), (m.net[2], W2, b2, (h2, h1)), (m.net[4], W3, b3, (n_out, h2))]:
        lin.weight.data = torch.from_numpy(W.reshape(shape)); lin.bias.data = torch.from_numpy(bias)
    with np.errstate(divide='ignore'):       # inv_std 0 marks a feature switched off (std = inf)
        std = np.where(inv_std > 0, 1 / inv_std, np.inf)
    m._set_norm({'transform': codes, 'mean': mean, 'std': std}); m.eval()
    return m


def load_mlp(d):
    if not os.path.exists(f'{d}/mlp.pt'):
        return load_mlp_bin(f'{d}/mlp.bin')
    cfg = json.load(open(f'{d}/config.json'))
    m = MLP(); m.load_state_dict(torch.load(f'{d}/mlp.pt', map_location='cpu')); m.eval(); m._set_norm(cfg['norm'])
    return m


def load_teacher(d):
    cfg = json.load(open(f'{d}/config.json'))
    m = Teacher(**cfg['cfg']); m.load_state_dict(torch.load(f'{d}/teacher.pt', map_location='cpu')); m.eval()
    m._set_norm(cfg['norm'])
    return m


def stop_score(y):
    """Score of the *_2h policies: stop at the first checkpoint (with n_res >= k) where this is below tau."""
    y = np.asarray(y)
    return np.maximum(y[..., 0] / HORIZONS[0], y[..., 1] / HORIZONS[1])
