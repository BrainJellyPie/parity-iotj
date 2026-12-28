"""Wrong constants on the second set of held-out systems: the network is trained and applied with laws whose constants are wrong. usage: exp_r11.py SEED"""
import sys; ARG = sys.argv[1]; sys.argv = ['x', 'none', ARG]
import os, time, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X, external2 as X2
EQ = X.EQ
def wrong(a):
    """the same windows with laws whose constants are wrong by a factor between 1.4 and 2.8 (up or down), which no change of unit can undo"""
    s, W_, off = a; L0 = list(laws.LAWS); laws.LAWS[:] = [(*l[:4], [c + o for c in l[4]], l[5]) for l, o in zip(L0, off)]; o = []
    for d in W_: e = dict(d); e['ck'] = laws.compile_checks(np.asarray(d['X'], float), d['dt'], laws=EQ); o.append(e)
    laws.LAWS[:] = L0; return s, o
if __name__ == '__main__':
    sd = int(ARG); t0 = time.time(); D = build.bank(sd); E = X2.bank(sd); sc, fr = X.models(sd); fi, _ = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); r = np.random.default_rng(sd + 50); off = r.choice([-1, 1], len(laws.LAWS)) * np.log(r.uniform(1.4, 2.8, len(laws.LAWS)))
    W_ = {}
    for s, w in list(D.items()) + list(E.items()): W_[s] = wrong((s, w, off))[1]
    print('windows', round(time.time() - t0), flush=True); tr = data.SYSTEMS; U = {s: fi[g][s] for g, f in enumerate(cv.FOLDS) for s in f}; net = M.fit_reliability(W_, tr, {s: U[s][0] for s in tr}, {s: U[s][1] for s in tr}, seed=sd, gkw=dict(kinds=(0,)), edge=False); R = {}
    for s in E: u = M.score_trees(sc, E, s); y = np.concatenate([d['y'] for d in E[s]]); R[s] = dict(wrong=float((M.decode(net, W_, s, *u, kinds=(0,)).argmax(1) == y).mean()), right=float((M.decode(fr, E, s, *u, kinds=(0,)).argmax(1) == y).mean()), scorer=float((u[0].argmax(1) == y).mean()))
    pickle.dump(R, open(X.OUT + f'r2_placebo_{sd}.pkl', 'wb')); print({k: round(np.mean([v[k] for v in R.values()]), 3) for k in ('scorer', 'wrong', 'right')}, round(time.time() - t0)); print('done')
