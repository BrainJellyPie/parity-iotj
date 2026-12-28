"""Build the evaluation bank: for every system and seed, N anonymous windows with random units, their descriptors and their compiled checks."""
import os, sys, time, pickle, numpy as np, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from units import *; import data, laws
CACHE = os.path.join(os.environ.get('PARITY_CACHE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache'), '')     # windows, scores, and trained models

def raw_features(x):
    """19 descriptors of the received values (scale-dependent), used by every feature-based baseline"""
    d = np.diff(x); s = x.std() + 1e-12; z = (x - x.mean()) / s; q = np.quantile(x, [.05, .25, .5, .75, .95]); ac = lambda k: float((z[k:] * z[:-k]).mean())
    return np.array([x.mean(), *q, x.min(), x.max(), s, np.log(np.abs(x).mean() + 1e-9), (z**3).mean(), (z**4).mean(), np.abs(d).mean(), np.abs(d).mean() / s, ac(1), ac(24), np.mean(x <= 0), np.mean(x == x.min()), (x.max() - x.min()) / (abs(x.mean()) + 1e-9)])

def inv_features(x, dt):
    """descriptors that do not change under x -> a x + b"""
    d = np.diff(x); s = x.std() + 1e-12; z = (x - x.mean()) / s; ac = lambda k: float((z[k:] * z[:-k]).mean()); r = np.ptp(x) + 1e-12
    return np.array([np.clip((z**3).mean(), -6, 6), np.log((z**4).mean() + 1e-3), np.log(np.abs(d).mean() / s + 1e-4), np.log(np.abs(np.diff(d)).mean() / s + 1e-4), ac(1), ac(4), ac(24), ac(48), np.mean(x - x.min() < .01 * r), np.mean(x.max() - x < .01 * r), np.mean(np.abs(d) < 1e-3 * r), np.log(dt) / 5, np.log(np.quantile(np.abs(d), .99) / (np.abs(d).mean() + 1e-12) + 1e-3)])

SP = np.array([SPEC[q] for q, _ in LAB]); ASINH = lambda v, s: np.arcsinh(v / s)
def can_features(x):
    """descriptors of T_u^-1(x) for every label: identical for any unit in which the same signal arrives"""
    q = np.quantile(x, [0, .05, .25, .5, .75, .95, 1.]); B = (q[None] - LB[:, None]) / LA[:, None]; s = x.std() / LA; m = np.abs((x.mean() - LB) / LA)
    lo, hi, a, b = SP.T; w = (b - a)[:, None]; P = np.clip((B - a[:, None]) / w, -3, 4)
    neg = np.array([np.mean((x - LB[l]) / LA[l] <= 0) for l in range(NL)])
    mg = np.sign(B[:, 3]) * np.log1p(np.abs(B[:, 3]) * 10) / 5; mh = np.sign(B[:, 5]) * np.log1p(np.abs(B[:, 5]) * 10) / 5
    lt = lambda v: np.log10(np.maximum(np.abs(v), 1e-6))
    return np.column_stack([P, mg, mh, np.log(s + 1e-9) / 5, np.clip(np.log(s / (m + 1e-9) + 1e-6), -8, 4) / 3, neg, np.clip((B[:, 6] - hi) / (hi - lo), -2, 1), np.clip((lt(B[:, 5]) - lt(np.maximum(a, 1e-3))) / (lt(b) - lt(np.maximum(a, 1e-3))), -2, 3)])
NINV, NCAN = 13, 14

def one(site, rng, drop=.15, corrupt=None, laws_=None):
    d = data.draw(site, rng, drop=drop)
    if corrupt is not None: d = corrupt(d, rng)
    return finish(d, laws_)

def finish(d, laws_=None):
    X = d['X']; d['raw'] = np.array([raw_features(x) for x in X]); d['inv'] = np.array([inv_features(x, d['dt']) for x in X], np.float32); d['can'] = np.array([can_features(x) for x in X], np.float32)
    d['ok'] = laws.plausible(X)[0]; d['ck'] = laws.compile_checks(X, d['dt'], laws=laws_); d['X'] = X.astype(np.float32); d.pop('B', None)
    return d

def bank(seed, n=150, systems=None, tag='', **kw):
    os.makedirs(CACHE, exist_ok=True); p = f'{CACHE}bank{tag}_{seed}.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    S = data.load(); D = {}
    for i, s in enumerate(data.SYSTEMS):
        if systems is not None and s not in systems: continue
        rng = np.random.default_rng([seed, i]); D[s] = [one(S[s], rng, **kw) for _ in range(n)]
    pickle.dump(D, open(p, 'wb')); return D

if __name__ == '__main__':
    for sd in map(int, sys.argv[1:]): t = time.time(); D = bank(sd); print(sd, {k: round(np.mean([len(x['ck']) for x in v])) for k, v in D.items()}, round(time.time() - t), flush=True)
