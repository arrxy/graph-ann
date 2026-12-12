"""Load the week-4 stopping models published on Hugging Face (same definitions as week4_models.ipynb).

    from huggingface_hub import snapshot_download
    root = snapshot_download('ar10067/graph-ann-learned-stopping')
    mlp = load_mlp(f'{root}/sift/k100/mlp_distilled/pooled')
    y = mlp.predict_raw(raw_feats)          # raw_feats: float32 [B, 24] in docs/trace_schema.md order
"""
import json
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


def load_mlp(d):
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
