"""Check of the published column names in all 25 files of the Brazilian archive. usage: exp_r8.py SEED"""
import sys; ARG = sys.argv[1]; sys.argv = ['x', ARG]
import os, time, pickle, glob, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from scipy.io import netcdf_file
from units import *; import data, build, laws, model as M, external as X, repair_fair as RF
sd = int(ARG); t0 = time.time(); sc, rel = X.models(sd); lam = np.log(.9 / (.1 / 65)); u = {'T': 'degC', 'Td': 'degC', 'RH': '%', 'p': 'hPa', 'v': 'm/s'}; K = list(X.HEAD); true = np.array([LI[(X.HEAD[k][0], u[X.HEAD[k][0]])] for k in K]); pub = np.array([LI[(X.PUBL[k], u[X.PUBL[k]])] for k in K]); R = {}; W = data.W
def soft(b): p = np.exp(b - b.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
for q, f in enumerate(sorted(glob.glob(data.DATA + 'inmet/*.nc'))):
    h = netcdf_file(f, mmap=False); x = np.array([h.variables[k][:].astype(float) for k in K]); x[x < -900] = np.nan; r = np.random.default_rng([sd, 6100 + q]); T = []; tries = 0
    while len(T) < 40 and tries < 200000:
        tries += 1; i = r.integers(0, x.shape[1] - W); z = x[:, i:i + W]
        if np.isfinite(z).mean(1).min() < .9: continue
        z = np.array([data.sig(np.interp(np.arange(W), np.where(np.isfinite(v))[0], v[np.isfinite(v)])) for v in z]); p = r.permutation(len(K)); T.append((p, build.finish(dict(X=z[p], y=true[p].copy(), dt=3600.), X.EQ)))
    D = [d for _, d in T]; P = np.concatenate([p for p, _ in T]); U, un = M.score_trees(sc, {'a': D}, 'a'); n = len(P); c = pub[P]; e = np.zeros((n, NL)); e[np.arange(n), c] = lam; o = {}
    with torch.no_grad():
        def dec(E): return np.concatenate([rel(M.Graph(D[b:b + 20], (U + E / float(torch.exp(rel.la)))[b * 12:(b + 20) * 12], np.repeat(un[None], len(D[b:b + 20]) * 12, 0), kinds=(0,))).numpy() for b in range(0, len(D), 20)])
        o['PARITY'] = soft(dec(e)); o['no record'] = soft(dec(0 * e))
    o['Scorer'] = soft(U * float(torch.exp(rel.la)) + e); ok = np.concatenate([d['ok'] for d in D]); ru = np.concatenate([RF.rule(d, pub[p], .06)[0] for p, d in T])
    m = {k: np.array([v[P == a].mean(0) for a in range(12)]) for k, v in o.items()}; R[os.path.basename(f)[:-15]] = dict(true=true, pub=pub, P={k: v.astype(np.float32) for k, v in m.items()}, windows=len(T), out=np.array([1 - ok[P == a, pub[a]].mean() for a in range(12)]), rule=np.array([np.bincount(ru[P == a]).argmax() for a in range(12)]))
    w = R[os.path.basename(f)[:-15]]; g = lambda k: w['P'][k].argmax(1); print(os.path.basename(f)[:-15], len(T), 'faulty', int((pub != true).sum()), {k: ('found', int(((g(k) != pub) & (pub != true)).sum()), 'repaired', int(((g(k) == true) & (pub != true)).sum()), 'false', int(((g(k) != pub) & (pub == true)).sum())) for k in ('PARITY', 'Scorer')}, 'range', int((w['out'] > .5).sum()), 'range false', int(((w['out'] > .5) & (pub == true)).sum()), 'rule', int(((w['rule'] != pub) & (pub != true)).sum()), int(((w['rule'] != pub) & (pub == true)).sum()), 'without names right', int((g('no record') == true).sum()), round(time.time() - t0), flush=True); pickle.dump(R, open(X.OUT + f'r2_inmet_{sd}.pkl', 'wb'))
print('done')
