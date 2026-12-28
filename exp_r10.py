"""Check of the published labels of the second set of held-out systems, in the units of their files. usage: exp_r10.py SEED"""
import sys; ARG = sys.argv[1]; sys.argv = ['x', ARG]
import os, time, pickle, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, laws, model as M, external as X, external2 as X2, published_units as PU, repair_fair as RF
sd = int(ARG); t0 = time.time(); sc, rel = X.models(sd); S = X2.load(); W = data.W; lam = {p: np.log(p / ((1 - p) / 65)) for p in (.9, .99)}; R = {}
UN_ = {'Shabakty Lake': dict(VPD='kPa', p='kPa'), 'Encanto Golf Course': dict(VPD='kPa', e='kPa'), 'South Greenland': dict(VPD='kPa', e='kPa'), 'Loobos Forest': dict(p='kPa'), 'Mato Grosso Fluxes': dict(p='kPa', RH='frac'), 'Saline Farmland': dict(VPD='kPa', p='kPa'), 'Charging Laboratory': dict(P='kW', Q='kvar'), 'Compressor Heat Recovery': dict(flow='L/min', P='kW')}
SKIP = {('Mato Grosso Fluxes', 'G'), ('Laboratory Building', 'flow')}                      # published in a unit that the vocabulary does not contain
def soft(b): p = np.exp(b - b.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
for j, s in enumerate(S):
    r = np.random.default_rng([sd, 7300 + j]); T, meta = [], []; tries = 0
    while len(T) < 60 and tries < 40000:
        tries += 1; t = S[s][r.integers(len(S[s]))]; n = len(t['ch'][0][1])
        if n < W: continue
        i = r.integers(0, n - W + 1)
        if t['active'] is not None and np.asarray(t['active'])[i:i + W].mean() < .3: continue
        x = np.array([v[i:i + W] for _, v, _ in t['ch']], float); k = np.isfinite(x).mean(1) >= .9
        if k.sum() < 4 or not k.all() and tries < 20000: continue
        lb = [LI[(q, {**PU.D_, **UN_.get(s, {})}[q])] for q, _, _ in t['ch']]; c = [a for a in range(len(k)) if k[a]]; p = r.permutation(c); z = []
        for a in p: v = x[a]; g = np.isfinite(v); z.append(data.sig(to_unit(lb[a], np.interp(np.arange(W), np.where(g)[0], v[g]))))
        T.append(build.finish(dict(X=np.array(z), y=np.array([lb[a] for a in p]), dt=t['dt']), X.EQ)); meta += [((id(t) if False else 0), t['ch'][a][0], a if len(S[s][0]['ch']) == len(t['ch']) else 100 + a, lb[a], (s, t['ch'][a][0]) not in SKIP) for a in p]
    U, un = M.score_trees(sc, {s: T}, s); n = len(meta); lb = np.array([m[3] for m in meta]); has = np.array([m[4] for m in meta]); ok = np.concatenate([d['ok'] for d in T]); o = {}
    with torch.no_grad():
        for pi, l in lam.items():
            e = np.zeros((n, NL)); e[np.arange(n)[has], lb[has]] = l; q = []; i = 0
            for d in T: m = len(d['y']); q.append(rel(M.Graph([d], U[i:i + m] + e[i:i + m] / float(torch.exp(rel.la)), np.repeat(un[None], m, 0), kinds=(0,))).numpy()); i += m
            o[('PARITY', pi)] = soft(np.concatenate(q)); o[('Scorer', pi)] = soft(U * float(torch.exp(rel.la)) + e)
    ru = np.concatenate([RF.rule(d, d['y'], .06)[0] for d in T]); keys = sorted({m for m in meta if m[4]}, key=str); R[s] = {m: dict(P={k: v[[a for a, q in enumerate(meta) if q == m]].mean(0).astype(np.float32) for k, v in o.items()}, out=float(1 - ok[[a for a, q in enumerate(meta) if q == m], m[3]].mean()), rule=int(np.bincount(ru[[a for a, q in enumerate(meta) if q == m]]).argmax()), n=sum(q == m for q in meta)) for m in keys}
    print(s, len(T), 'labels', len(keys), {f'{m[1]}{m[2]}': (LAB[m[3]], LAB[v['P'][('PARITY', .9)].argmax()], round(float(v['P'][('PARITY', .9)][m[3]]), 2)) for m, v in R[s].items() if v['P'][('PARITY', .9)].argmax() != m[3] or v['P'][('PARITY', .9)][m[3]] < .5}, 'single', sum(v['P'][('Scorer', .9)].argmax() != m[3] for m, v in R[s].items()), 'rule', sum(v['rule'] != m[3] for m, v in R[s].items()), 'range', sum(v['out'] > .5 for v in R[s].values()), round(time.time() - t0), flush=True); pickle.dump(R, open(X.OUT + f'r2_audit2_{sd}.pkl', 'wb'))
print('done', sum(len(v) for v in R.values()))
