"""Repair with and without the agreement among the channels of a match, on the training systems. usage: exp_r3.py SEED"""
import sys; ARG = sys.argv[1]; sys.argv = ['x', ARG]
import os, time, pickle, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X, baselines as Z
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); sd = int(ARG); F = cv.FOLDS; t0 = time.time(); EQ = X.EQ; D = build.bank(sd); fi, inn = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); S = data.load(); lam = np.log(.9 / (.1 / 65))
class Votes(M.Reliability):
    def forward(s, g, all=False, iters=None):
        U = g.U * torch.exp(s.la) + s.bu * g.un
        if g.k == 0: return [U] if all else U
        B = U.index_put((g.ec, g.el), s.weights(g), accumulate=True); return [U, B] if all else B
def fitnet(cls, tr, US, UN, **kw):
    old = M.Reliability; M.Reliability = cls; m = M.fit_reliability(D, tr, US, UN, seed=sd, gkw=dict(kinds=(0,)), edge=False, **kw); M.Reliability = old; return m
def dec(m, T, U, un, E=None, bs=40):
    o = []; i = 0
    with torch.no_grad():
        for b in range(0, len(T), bs):
            it = T[b:b + bs]; n = sum(len(d['y']) for d in it); u = U[i:i + n] if E is None else U[i:i + n] + E[i:i + n] / float(torch.exp(m.la)); o.append(m(M.Graph(it, u, np.repeat(un[None], n, 0), kinds=(0,))).numpy()); i += n
    return np.concatenate(o)
def merged(s, k, rng, n=12):
    o = []
    for _ in range(n):
        P = [data.draw(S[x], rng) for x in [s] + list(rng.choice([x for x in data.SYSTEMS if x != s], k - 1, replace=False))]; d = dict(X=np.concatenate([p['X'] for p in P]), y=np.concatenate([p['y'] for p in P]), dt=P[0]['dt'], own=np.concatenate([np.full(len(p['y']), i == 0) for i, p in enumerate(P)])); o.append(build.finish(d, EQ))
    return o
R = {}
for g, f in enumerate(F):
    tr = list(inn[g]); US, UN = {s: inn[g][s][0] for s in tr}, {s: inn[g][s][1] for s in tr}; N = {'PARITY': MS[g], 'One round': fitnet(M.Reliability, tr, US, UN, iters=1), 'Votes': fitnet(Votes, tr, US, UN)}; sc = M.fit_trees(D, [s for s in data.SYSTEMS if s not in f], seed=sd)
    for s in f:
        r = np.random.default_rng([sd, 81, data.SYSTEMS.index(s)]); T = D[s]; U, un = fi[g][s]; y = np.concatenate([d['y'] for d in T]); n = len(y); cov = np.concatenate([[any(laws.KIND[c['law']] == 0 and all(d['y'][i] == l for i, l in c['m']) and v in [i for i, _ in c['m']] for c in d['ck']) for v in range(len(d['y']))] for d in T])
        for m, net in N.items(): z = dec(net, T, U, un).argmax(1) == y; R[('clean', 0, m, s)] = (z.mean(), z[cov].mean() if cov.any() else np.nan)
        for kind in ('unit', 'label'):
            for p in (.1, .3, .5):
                c = y.copy(); h = r.random(n) < p
                for i in np.where(h)[0]:
                    a = [l for l in np.where(LQ == LQ[y[i]])[0] if l != y[i]] if kind == 'unit' else list(np.where(LQ != LQ[y[i]])[0])
                    if a: c[i] = r.choice(a)
                E = np.zeros((n, NL)); E[np.arange(n), c] = lam
                for m, net in N.items(): z = dec(net, T, U, un, E).argmax(1) == y; R[(kind, p, m, s)] = (z.mean(), z[cov].mean() if cov.any() else np.nan)
        for k in (4,):
            Tm = merged(s, k, r); Um, um = M.score_trees(sc, {s: Tm}, s); ym = np.concatenate([d['y'] for d in Tm]); own = np.concatenate([d['own'] for d in Tm]); cm = np.concatenate([[any(all(d['y'][i] == l for i, l in c['m']) and v in [i for i, _ in c['m']] for c in d['ck']) for v in range(len(d['y']))] for d in Tm])
            for m, net in N.items(): z = dec(net, Tm, Um, um).argmax(1) == ym; q = own & cm; R[('merged', k, m, s)] = (z[own].mean(), z[q].mean() if q.any() else np.nan)
    pickle.dump(R, open(OUT + f'r1_support_{sd}.pkl', 'wb')); K = sorted({k[:2] for k in R}, key=str)
    print(sd, g, round(time.time() - t0), {k: {m: tuple(np.round(np.nanmean([R[(*k, m, s)] for s in data.SYSTEMS if (*k, m, s) in R], 0), 3)) for m in N} for k in K}, flush=True)
