"""Controlled degradations, gateway merging, and repair of recorded labels. Its functions are used by exp_r3.py, exp_r12.py, and repair_fair.py. usage: robust.py SEED"""
import sys, os, time, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, theory, model as M, baselines as Z
sd = int(sys.argv[1]); N = 24; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); D = build.bank(sd); F = cv.FOLDS; S = data.load(); t0 = time.time()
MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); EQ = [laws.LN[i] for i in range(laws.NLAW) if laws.KIND[i] == 0]

# ------------------------------------------------------------------ degradations act on base-unit signals, before the unit is applied
def gain(e): return lambda B, r: B * (1 + e * r.standard_normal((len(B), 1)))
def noise(e): return lambda B, r: B + e * np.maximum(B.std(1, keepdims=True), 1e-3 * np.abs(B).mean(1, keepdims=True)) * r.standard_normal(B.shape)
def skew(k): return lambda B, r: np.array([np.roll(b, int(r.integers(-k, k + 1))) for b in B])
def hold(p):
    def f(B, r):
        B = B.copy()
        for b in B:
            m = r.random(len(b)) < p; m[0] = False; i = np.where(~m, np.arange(len(b)), 0); b[:] = b[np.maximum.accumulate(i)]
        return B
    return f
COND = {'clean': [None], 'gain': [.01, .02, .05, .1], 'noise': [.02, .05, .1, .2], 'skew': [1, 2, 4, 8], 'hold': [.1, .2, .4, .6], 'drop': [0., .3, .5, .7], 'merge': [2, 3, 4]}
FN = dict(gain=gain, noise=noise, skew=skew, hold=hold)
def make(s, kind, v, rng):
    out = []
    for _ in range(N):
        if kind == 'drop': d = data.draw(S[s], rng, drop=v, keep=2)
        elif kind == 'merge':                                              # channels of v different systems arrive at one gateway, sampled at the same rate
            o = [s] + list(rng.choice([x for x in data.SYSTEMS if x != s], v - 1, replace=False)); P = [data.draw(S[x], rng) for x in o]; d = dict(X=np.concatenate([p['X'] for p in P]), y=np.concatenate([p['y'] for p in P]), dt=P[0]['dt'], own=np.concatenate([np.full(len(p['y']), i == 0) for i, p in enumerate(P)]))
        else:
            d = data.draw(S[s], rng)
            if kind != 'clean': B = FN[kind](v)(d['B'], rng); d['X'] = np.array([data.sig(to_unit(l, b)) for l, b in zip(d['y'], B)])
        out.append(build.finish(d, EQ))
    return out

import torch
torch_exp = lambda t: torch.exp(t).item()
def typical(X, lb):
    """distance outside the typical sensor range under the recorded label, in range widths"""
    o = []
    for x, l in zip(X, lb): b = to_base(l, x); lo, hi = SPEC[LAB[l][0]][2:]; q = np.quantile(b, [.05, .95]); w = hi - lo; o.append(max(lo - q[0], q[1] - hi, 0) / w)
    return np.array(o)
def decode_claim(m, D, s, U, un, E, bs=50):
    """the recorded label enters as one more observation of the variable node"""
    out = []; i = 0
    with torch.no_grad():
        for b in range(0, len(D[s]), bs):
            it = D[s][b:b + bs]; n = sum(len(d['y']) for d in it); g = M.Graph(it, U[i:i + n] + E[i:i + n] / torch_exp(m.la), np.repeat(un[None], n, 0), kinds=(0,)); out.append(m(g).numpy()); i += n
    return np.concatenate(out)

# ------------------------------------------------------------------ recorded labels with injected mistakes
def corrupt_labels(y, t, kind, rng):
    y = y.copy(); C = len(y); bad = np.zeros(C, bool)
    if kind == 'unit':
        c = [i for i in range(C) if (LQ == LQ[y[i]]).sum() > 1]; c = rng.permutation(c)[:t]
        for i in c: y[i] = rng.choice([l for l in np.where(LQ == LQ[y[i]])[0] if l != y[i]]); bad[i] = True
    else:                                                                  # two channels exchange their labels
        p = [(i, j) for i in range(C) for j in range(i) if LQ[y[i]] != LQ[y[j]]]
        if p: i, j = p[rng.integers(len(p))]; y[i], y[j] = y[j], y[i]; bad[[i, j]] = True
    return y, bad

if __name__ == '__main__':
    R, Q = {}, []
    for g, f in enumerate(F):
        tr = [s for h in F for s in h if s not in f]; sc = M.fit_trees(D, tr, seed=sd); B = {'ExtraTrees': Z.et(D, tr, sd), 'LightGBM + laws': Z.gbm_law(D, tr, sd), 'ExtraTrees + laws': Z.et_law(D, tr, sd)}
        for s in f:
            rng = np.random.default_rng([sd, 77, data.SYSTEMS.index(s)])
            for kind, vs in COND.items():
                for v in vs:
                    T = {s: make(s, kind, v, rng)}; y = np.concatenate([d['y'] for d in T[s]]); k = np.concatenate([d.get('own', np.ones(len(d['y']), bool)) for d in T[s]]); U, un = M.score_trees(sc, T, s); P = {'Scorer': U, 'PARITY': M.decode(MS[g], T, s, U, un, kinds=(0,))}; P.update({n: b(T, s) for n, b in B.items()})
                    for n, p in P.items(): R[(s, kind, v, n)] = float((p.argmax(1) == y)[k].mean())
                    if kind == 'clean':                                    # metadata repair on the clean windows
                        lam = np.log(.9 / (.1 / 65))
                        for mode, t in (('unit', 1), ('unit', 2), ('swap', 1)):
                            cl = []; bd = []
                            for d in T[s]: a, b = corrupt_labels(d['y'], t, mode, rng); cl.append(a); bd.append(b)
                            cc, bb = np.concatenate(cl), np.concatenate(bd); i = np.concatenate([[q] * len(d['y']) for q, d in enumerate(T[s])]); E = np.zeros_like(U); E[np.arange(len(cc)), cc] = lam
                            a = float(torch_exp(MS[g].la)); pp = {'PARITY': decode_claim(MS[g], T, s, U, un, E), 'Scorer': U * a + E}; pp.update({n: b(T, s) + E for n, b in B.items()}); nb = np.arange(len(cc))
                            rg = np.array([[laws.plausible(d['X'])[0][c, l] for c, l in enumerate(lb)] for d, lb in zip(T[s], cl)], dtype=object); okr = np.concatenate([np.array(x, bool) for x in rg])
                            if mode == 'unit' and t == 1:                  # what the algebra of the laws says about each injected mistake
                                ct = np.full(len(cc), -1); q0 = 0
                                for d, lb, b in zip(T[s], cl, bd):
                                    code = theory.Code(d['ck'], d['y'])
                                    for c in np.where(b)[0]: ct[q0 + c] = code.category(lb, c)
                                    q0 += len(lb)
                                Q.append(dict(system=s, mode='category', t=t, method='algebra', cat=ct, bad=bb))
                            typ = np.concatenate([typical(d['X'], lb) for d, lb in zip(T[s], cl)])
                            for n, p in pp.items():
                                z = np.exp(p - p.max(1, keepdims=True)); z /= z.sum(1, keepdims=True); Q.append(dict(system=s, mode=mode, t=t, method=n, y=y, claim=cc, bad=bb, i=i, susp=1 - z[nb, cc], fix=z.argmax(1)))
                            Q.append(dict(system=s, mode=mode, t=t, method='Range rule', y=y, claim=cc, bad=bb, i=i, susp=typ + 2 * ~okr, fix=cc))
            print(sd, s, round(R[(s, 'clean', None, 'PARITY')], 2), round(time.time() - t0), flush=True)
        pickle.dump((R, Q), open(OUT + f'robust_{sd}.pkl', 'wb'))
