"""Comparison methods. Each method returns predict(D, system) -> log-probabilities (channels x labels). All methods get the same windows, folds and labels."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, os
from units import *; import laws, model as M
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import QuantileTransformer
import lightgbm as lgb
cat = lambda D, sy, k: np.concatenate([d[k] for s in sy for d in D[s]])
def full(p, cls): q = np.full((len(p), NL), 1e-4); q[:, cls] = np.maximum(p, 1e-4); return np.log(q)

# --------------------------------------------------------- per-channel classifiers on 19 descriptors
def skl(make, feats='raw'):
    f = (lambda D, sy: cat(D, sy, 'raw')) if feats == 'raw' else (lambda D, sy: np.concatenate([cat(D, sy, 'raw'), law_features(D, sy)], 1))
    def fit(D, tr, seed=0): m = make(seed).fit(f(D, tr), cat(D, tr, 'y')); return lambda D, s: full(m.predict_proba(f(D, [s])), m.classes_)
    return fit
def law_features(D, sy):
    """for every channel and label: evidence of the best check that supports it, plus the number of supporting checks"""
    out = []
    for s in sy:
        for d in D[s]:
            a = np.zeros((len(d['y']), NL))
            for c in d['ck']:
                if laws.KIND[c['law']] != 0: continue
                e = np.exp(-.5 * (abs(c['d']) / .03)**2) * np.exp(-c['s'] / .05)
                for v, l in c['m']: a[v, l] = max(a[v, l], e)
            out.append(a)
    return np.concatenate(out)
rf = skl(lambda s: RandomForestClassifier(300, min_samples_leaf=2, n_jobs=2, random_state=s))
et = skl(lambda s: ExtraTreesClassifier(300, min_samples_leaf=3, n_jobs=2, random_state=s))
_l = lambda s: lgb.LGBMClassifier(n_estimators=60, learning_rate=.1, num_leaves=15, min_child_samples=20, min_child_weight=.1, reg_lambda=1., max_delta_step=1., verbose=-1, n_jobs=int(os.environ.get('PARITY_THREADS', '2')), random_state=s)     # a bounded step keeps rare labels from diverging
gbm = skl(_l); gbm_law = skl(_l, 'law'); et_law = skl(lambda s: ExtraTreesClassifier(300, min_samples_leaf=3, n_jobs=2, random_state=s), 'law')

# --------------------------------------------------------- small torch trainers
def _train(net, X, y, w, epochs, bs, lr, wd=1e-3, seed=0, lossf=None):
    torch.manual_seed(seed); o = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=epochs * (len(y) // bs + 1)); net.train()
    for _ in range(epochs):
        for b in torch.randperm(len(y)).split(bs): l = (Fn.cross_entropy(net(*[x[b] for x in X]), y[b], reduction='none') * w[b]).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); o.step(); sch.step()
    return net.eval()
def _w(D, tr): w = np.concatenate([np.full(len(d['y']), 1. / sum(len(e['y']) for e in D[s])) for s in tr for d in D[s]]); return torch.tensor(w / w.mean(), dtype=torch.float32)

class TabM(nn.Module):
    """MLP ensemble with shared weights and per-member scaling (batch-ensemble form)"""
    def __init__(s, d, k=16, h=192, p=.1):
        super().__init__(); s.r = nn.Parameter(torch.where(torch.rand(k, d) < .5, -1., 1.)); s.a = nn.Linear(d, h); s.s1 = nn.Parameter(torch.ones(k, h)); s.b = nn.Linear(h, h); s.s2 = nn.Parameter(torch.ones(k, h)); s.o = nn.Parameter(torch.randn(k, h, NL) * .01); s.p = nn.Dropout(p)
    def forward(s, x): x = x[:, None] * s.r; x = s.p(Fn.relu(s.a(x) * s.s1)); x = s.p(Fn.relu(s.b(x) * s.s2)); return torch.log(torch.softmax(torch.einsum('nkh,khl->nkl', x, s.o), -1).mean(1) + 1e-8)
def tabm(D, tr, seed=0):
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=500, random_state=0).fit(cat(D, tr, 'raw')); t = lambda x: torch.tensor(np.clip(qt.transform(x), -4, 4), dtype=torch.float32)
    torch.manual_seed(seed); m = _train(TabM(19), [t(cat(D, tr, 'raw'))], torch.tensor(cat(D, tr, 'y')), _w(D, tr), 12, 256, 3e-3, seed=seed)
    def pr(D, s):
        with torch.no_grad(): return m(t(cat(D, [s], 'raw'))).numpy()
    return pr

def _shape(D, sy):
    X = np.concatenate([d['X'] for s in sy for d in D[s]]); m, sd = X.mean(1, keepdims=True), X.std(1, keepdims=True) + 1e-9; sl = lambda v: np.sign(v) * np.log1p(np.abs(v)); q = np.quantile(X, [.05, .5, .95], axis=1).T
    return torch.tensor(((X - m) / sd)[:, None], dtype=torch.float32), torch.tensor(np.concatenate([sl(m), sl(sd), sl(q), np.log(sd)], 1), dtype=torch.float32)
class Inception(nn.Module):
    """InceptionTime block stack with an extra scale input"""
    def __init__(s, c=24, ns=6):
        super().__init__(); s.bl = nn.ModuleList(); i = 1
        for _ in range(3): s.bl.append(nn.ModuleList([nn.Conv1d(i, c, 1), *[nn.Conv1d(c, c, k, padding=k // 2) for k in (9, 19, 39)], nn.Conv1d(i, c, 1), nn.BatchNorm1d(4 * c), nn.Conv1d(i, 4 * c, 1)])); i = 4 * c
        s.sc = nn.Sequential(nn.Linear(ns, 64), nn.ReLU()); s.o = nn.Sequential(nn.Linear(4 * c + 64, 96), nn.ReLU(), nn.Dropout(.2), nn.Linear(96, NL))
    def forward(s, x, z):
        for a, b, c, d, e, n, r in s.bl: u = a(x); x = Fn.relu(n(torch.cat([b(u), c(u), d(u), e(Fn.max_pool1d(x, 3, 1, 1))], 1)) + r(x)); x = Fn.max_pool1d(x, 2)
        return s.o(torch.cat([x.mean(-1), s.sc(z)], 1))
def inception(D, tr, seed=0):
    X, Z = _shape(D, tr); mu, sd = Z.mean(0), Z.std(0) + 1e-3; torch.manual_seed(seed); m = _train(Inception(), [X, (Z - mu) / sd], torch.tensor(cat(D, tr, 'y')), _w(D, tr), 4, 128, 3e-3, seed=seed)
    def pr(D, s):
        x, z = _shape(D, [s])
        with torch.no_grad(): return np.concatenate([torch.log_softmax(m(a, (b - mu) / sd), 1).numpy() for a, b in zip(x.split(256), z.split(256))])
    return pr

_MZ = {}
def mantis_embed(D, s, tag):
    """frozen MantisV2 embedding of each channel, computed once per bank"""
    import build; p = f'{build.CACHE}mantis_{tag}_{s.replace(" ", "_")}.npy'
    if os.path.exists(p): return np.load(p)
    from mantis.architecture import MantisV2
    if 'net' not in _MZ: n = MantisV2(device='cpu', return_transf_layer=2, output_token='combined'); _MZ['net'] = n.from_pretrained('paris-noah/MantisV2').eval()
    X, _ = _shape(D, [s]); X = Fn.interpolate(X, size=512, mode='linear', align_corners=False)
    with torch.no_grad(): E = np.concatenate([_MZ['net'](x).reshape(len(x), -1).numpy() for x in X.split(128)]).astype(np.float32)
    np.save(p, E); return E
def mantis(tag):
    def fit(D, tr, seed=0):
        g = lambda D, sy: (torch.tensor(np.concatenate([mantis_embed(D, s, tag) for s in sy])), _shape(D, sy)[1]); E, Z = g(D, tr); me, se, mz, sz = E.mean(0), E.std(0) + 1e-3, Z.mean(0), Z.std(0) + 1e-3
        class H(nn.Module):
            def __init__(s): super().__init__(); s.a = nn.Sequential(nn.Dropout(.3), nn.Linear(E.shape[1], 96), nn.ReLU()); s.b = nn.Sequential(nn.Linear(6, 64), nn.ReLU()); s.o = nn.Sequential(nn.Dropout(.2), nn.Linear(160, 96), nn.ReLU(), nn.Linear(96, NL))
            def forward(s, e, z): return s.o(torch.cat([s.a(e), s.b(z)], 1))
        torch.manual_seed(seed); m = _train(H(), [(E - me) / se, (Z - mz) / sz], torch.tensor(cat(D, tr, 'y')), _w(D, tr), 12, 256, 2e-3, seed=seed)
        def pr(D, s):
            e, z = g(D, [s])
            with torch.no_grad(): return torch.log_softmax(m((e - me) / se, (z - mz) / sz), 1).numpy()
        return pr
    return fit

# --------------------------------------------------------- multi-channel context without physics
def _pad(D, sy, f, Cm=12):
    n = sum(len(D[s]) for s in sy); d = f(D, sy); X = torch.zeros(n, Cm, d.shape[1]); K = torch.zeros(n, Cm, dtype=torch.bool); Y = torch.zeros(n, Cm, dtype=torch.long); W = torch.zeros(n, Cm); i = j = 0
    for s in sy:
        w = 1. / sum(len(e['y']) for e in D[s])
        for e in D[s]: c = len(e['y']); X[j, :c] = d[i:i + c]; K[j, :c] = True; Y[j, :c] = torch.tensor(e['y']); W[j, :c] = w; i += c; j += 1
    return X, K, Y, W / W[K].mean()
class SetTransformer(nn.Module):
    """channels of one system attend to each other"""
    def __init__(s, d, h=128, p=.1): super().__init__(); s.i = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h)); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(h, 4, 2 * h, p, batch_first=True, norm_first=True), 3, enable_nested_tensor=False); s.o = nn.Linear(h, NL)
    def forward(s, x, k): return s.o(s.t(s.i(x), src_key_padding_mask=~k))
def settf(D, tr, seed=0, epochs=25, bs=64, lr=1.5e-3):
    qt = QuantileTransformer(output_distribution='normal', n_quantiles=500, random_state=0).fit(cat(D, tr, 'raw')); f = lambda D, sy: torch.tensor(np.clip(qt.transform(cat(D, sy, 'raw')), -4, 4), dtype=torch.float32)
    X, K, Y, W = _pad(D, tr, f); torch.manual_seed(seed); m = SetTransformer(19); o = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=epochs * (len(X) // bs + 1)); m.train()
    for _ in range(epochs):
        for b in torch.randperm(len(X)).split(bs): k = K[b]; l = (Fn.cross_entropy(m(X[b], k)[k], Y[b][k], reduction='none') * W[b][k]).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step()
    m.eval()
    def pr(D, s):
        X, K, _, _ = _pad(D, [s], f)
        with torch.no_grad(): return torch.log_softmax(m(X, K)[K], 1).numpy()
    return pr
def cooc_crf(base, lam=.5, iters=8):
    """Sato-style structured output: pairwise CRF whose potentials are the co-occurrence statistics of quantities in the training systems"""
    def fit(D, tr, seed=0):
        b = base(D, tr, seed); N = np.full((NQ, NQ), .5); c = np.full(NQ, 1.); n = 0
        for s in tr:
            for d in D[s]:
                q = LQ[d['y']]; n += 1; u, m = np.unique(q, return_counts=True); c[u] += 1
                for i, a in enumerate(u): N[a, u] += 1; N[a, a] -= m[i] == 1
        P = np.clip(np.log(N * n / np.outer(c, c)), -3, 2)[LQ][:, LQ] * lam
        def pr(D, s):
            U = b(D, s); out = []; i = 0
            for d in D[s]:
                k = len(d['y']); u = U[i:i + k]; i += k; q = np.exp(u - u.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
                for _ in range(iters): m = q @ P; z = u + (m.sum(0) - m) / max(k - 1, 1) * 2; q = .5 * q + .5 * (lambda e: e / e.sum(1, keepdims=True))(np.exp(z - z.max(1, keepdims=True)))
                out.append(np.log(q + 1e-9))
            return np.concatenate(out)
        return pr
    return fit
def law_match(base, thr=.06):
    """rule engine: accept the best-fitting law matches greedily, label the rest by the classifier"""
    def fit(D, tr, seed=0):
        b = base(D, tr, seed)
        def pr(D, s):
            U = b(D, s).copy(); i = 0
            for d in D[s]:
                k = len(d['y']); fix = {}
                for c in sorted((c for c in d['ck'] if laws.KIND[c['law']] == 0), key=lambda c: abs(c['d']) + c['s']):
                    if abs(c['d']) + c['s'] > thr: break
                    if all(fix.get(v, l) == l for v, l in c['m']): fix.update(dict(c['m']))
                for v, l in fix.items(): U[i + v, l] = 50.
                i += k
            return U
        return pr
    return fit
