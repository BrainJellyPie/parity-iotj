"""Repair of recorded labels with comparison methods at full strength. usage: repair_fair.py SEED
The probabilities of the comparison methods keep a floor of 1e-8, their evidence is tested at several temperatures, and a rule that uses the laws alone is added.
Part 1 repeats the windows and label errors of robust.py (one wrong unit, two wrong units, two exchanged labels). Part 2 gives every label an error with a fixed probability."""
import sys; ARG = sys.argv[1]; sys.argv = ['x', ARG]
import os, time, pickle, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from units import *; import robust as B0, data, build, cv, laws, theory, model as M, external as X, baselines as Z
def full(p, cls): q = np.full((len(p), NL), 1e-8); q[:, cls] = np.maximum(p, 1e-8); return np.log(q / q.sum(1, keepdims=True))
Z.full = full; sd = int(ARG); OUT = B0.OUT; F = cv.FOLDS; t0 = time.time(); lam = np.log(.9 / (.1 / 65)); TT = (.5, .75, 1, 1.5, 2, 3); TH = (.02, .06, .1)
LAWX = ['Macapa Station', 'Rome Network', 'Namib Coast', 'Beech Forest', 'Jaw Crusher', 'Ventilation Meter']; LAWM = [s for s in data.SYSTEMS if s not in data.NOLAW + ['Beijing']]
def rule(d, claim, thr):
    """change one label at a time as long as the change makes more laws hold; returns labels and suspicion"""
    lab = np.array(claim); A = [(c['m'], abs(c['d']) + c['s']) for c in d['ck'] if laws.KIND[c['law']] == 0 and abs(c['d']) + c['s'] <= thr]; C = len(lab); su = None
    for _ in range(C + 1):
        sat = np.zeros(C); g = {}
        for m, r in A:
            bad = [(v, l) for v, l in m if lab[v] != l]
            if not bad:
                for v, _ in m: sat[v] += 1
            elif len(bad) == 1: a = g.setdefault(bad[0], [0, 0.]); a[0] += 1; a[1] += r
        net = {k: (a[0] - sat[k[0]], -a[1] / a[0]) for k, a in g.items()}
        if su is None: su = -sat.astype(float); [su.__setitem__(v, max(su[v], n[0])) for (v, _), n in net.items()]
        if not net: break
        k = max(net, key=net.get)
        if net[k][0] <= 0: break
        lab[k[0]] = k[1]
    return lab, su
def methods(T, s, cl, U, un, net, gb, eb, kinds=None):
    cc = np.concatenate(cl); nb = np.arange(len(cc)); E = np.zeros((len(cc), NL)); E[nb, cc] = lam; a = float(torch.exp(net.la)); o = {}
    P = {'PARITY': B0.decode_claim(net, T, s, U, un, E), 'Scorer': U * a + E, **{f'LightGBM + laws T{q}': gb / q + E for q in TT}, **{f'ExtraTrees + laws T{q}': eb / q + E for q in TT}}
    for n, p in P.items(): z = np.exp(p - p.max(1, keepdims=True)); z /= z.sum(1, keepdims=True); o[n] = (z.argmax(1), 1 - z[nb, cc])
    for h in TH: r = [rule(d, c, h) for d, c in zip(T[s], cl)]; o[f'Law check {h}'] = (np.concatenate([x[0] for x in r]), np.concatenate([x[1] for x in r]))
    return cc, o
if __name__ == '__main__':
    D = build.bank(sd); E_ = X.bank(sd); MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); fs, fr = X.models(sd); fi, _ = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); S = B0.S; Q, R = [], {}
    def share(DD, s, U, un, net, gbf, ebf, r):
        T = {s: DD[s][:60]}; y = np.concatenate([d['y'] for d in T[s]]); n = len(y); C = [len(d['y']) for d in T[s]]; gb, eb = gbf(T, s), ebf(T, s)
        cov = np.concatenate([[any(c['law'] < laws.NLAW and laws.KIND[c['law']] == 0 and all(d['y'][i] == l for i, l in c['m']) and v in [i for i, _ in c['m']] for c in d['ck']) for v in range(len(d['y']))] for d in T[s]])
        for kind in ('unit', 'label'):
            for p in (.1, .2, .3, .5):
                c = y.copy(); h = r.random(n) < p
                for i in np.where(h)[0]:
                    a = [l for l in np.where(LQ == LQ[y[i]])[0] if l != y[i]] if kind == 'unit' else list(np.where(LQ != LQ[y[i]])[0])
                    if a: c[i] = r.choice(a)
                cc, o = methods(T, s, np.split(c, np.cumsum(C)[:-1]), U[:n], un, net, gb, eb); o = {'claimed': (cc, None), **o}
                for k, (z, _) in o.items(): R[(kind, p, k, s)] = ((z == y).mean(), (z == y)[cov].mean() if cov.any() else np.nan)
    for g, f in enumerate(F + [list(X.load())]):
        ext = g == len(F); tr = data.SYSTEMS if ext else [s for h in F for s in h if s not in f]; gbf, ebf = Z.gbm_law(D, tr, sd), Z.et_law(D, tr, sd); sc = None if ext else M.fit_trees(D, tr, seed=sd)
        for s in f:
            u = M.score_trees(fs, E_, s) if ext else fi[g][s]; share(E_ if ext else D, s, *u, fr if ext else MS[g], gbf, ebf, np.random.default_rng([sd, 78, (data.SYSTEMS + list(X.load())).index(s)]))
            if ext or sd == 2: continue
            rng = np.random.default_rng([sd, 77, data.SYSTEMS.index(s)]); T = {s: B0.make(s, 'clean', None, rng)}; y = np.concatenate([d['y'] for d in T[s]]); U, un = M.score_trees(sc, T, s); gb, eb = gbf(T, s), ebf(T, s); i = np.concatenate([[q] * len(d['y']) for q, d in enumerate(T[s])])
            for mode, t in (('unit', 1), ('unit', 2), ('swap', 1)):
                cl, bd = zip(*[B0.corrupt_labels(d['y'], t, mode, rng) for d in T[s]]); bb = np.concatenate(bd); cc, o = methods(T, s, cl, U, un, MS[g], gb, eb)
                if mode == 'unit' and t == 1:
                    ct = np.full(len(cc), -1); q0 = 0
                    for d, lb, b in zip(T[s], cl, bd):
                        code = theory.Code(d['ck'], d['y'])
                        for c in np.where(b)[0]: ct[q0 + c] = code.category(lb, c)
                        q0 += len(lb)
                    Q.append(dict(system=s, mode='category', t=t, method='algebra', cat=ct, bad=bb))
                for n, (z, su) in o.items(): Q.append(dict(system=s, mode=mode, t=t, method=n, y=y, claim=cc, bad=bb, i=i, susp=su, fix=z))
        print(sd, g, round(time.time() - t0), flush=True); pickle.dump((R, Q), open(OUT + f'repairfair_{sd}.pkl', 'wb'))
