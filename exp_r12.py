"""Tests on the 22 held-out systems with laws, with the pairwise classifier with laws in every test.
usage: exp_r12.py repair|field SEED
repair: recorded labels that are wrong with a given probability, and one wrong unit in each window by the class of the algebra
field:  degraded data, and channels that behave like separate devices, each with its own calibration error and reading noise"""
import sys; MODE, ARG = sys.argv[1], sys.argv[2]; sys.argv = ['x', ARG]
import os, time, json, pickle, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, theory, model as M, external as X, external2 as X2, baselines as Z, repair_fair as RF
from sklearn.ensemble import ExtraTreesClassifier
sd = int(ARG); t0 = time.time(); D = build.bank(sd); tr = data.SYSTEMS; KW = dict(kinds=(0,)); OUT = X.OUT; EQ = X.EQ; sc, fr = X.models(sd); fi, _ = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb'))
HO = json.load(open(OUT + 'v4.json'))['groups']['HO']; E = {**X.bank(sd), **X2.bank(sd)}; E = {s: E[s] for s in HO}; S = {**X.load(), **X2.load()}; la = float(torch.exp(fr.la)); lam = lambda pi: np.log(pi / ((1 - pi) / 65)); yv = lambda T: np.concatenate([d['y'] for d in T])
def covered(d, v): return any(laws.KIND[c['law']] == 0 and all(d['y'][i] == l for i, l in c['m']) and any(i == v for i, _ in c['m']) for c in d['ck'])
def learned(w):
    n = sum(len(d['y']) for d in w); a = np.zeros((n, NL), np.float32); b = np.zeros((n, NL), np.float32)
    with torch.no_grad():
        g = M.Graph(w, np.zeros((n, NL)), np.zeros((n, NL)), kinds=(0,))
        if g.k: e = fr.weights(g).numpy(); ix = (g.ec.numpy(), g.el.numpy()); np.maximum.at(a, ix, e); np.add.at(b, ix, e)
    return np.stack([a, b], -1)
rows = lambda inv, can, n, l, f: np.concatenate([M._rows(inv, can, n, l), f[n, l]], 1).astype(np.float32)
def label_scoring():
    f = np.concatenate([learned(D[s]) for s in tr]); inv, can, ok, y, w = [t.numpy() for t in M.stack(D, tr)]; ok = ok.copy(); ok[np.arange(len(y)), y] = True; ok &= np.isin(np.arange(NQ), LQ[y])[LQ][None]
    r = np.random.default_rng(sd); n, l = np.where(ok); t = l == y[n]; k = t | (r.random(len(n)) < 8 / np.maximum(ok.sum(1)[n] - 1, 1)) | (f[n, l].max(1) > 0) & (r.random(len(n)) < .5); n, l, t = n[k], l[k], t[k]; m = ExtraTreesClassifier(300, min_samples_leaf=5, n_jobs=1, random_state=sd).fit(rows(inv, can, n, l, f), t, sample_weight=w[n])
    def pr(T):
        """log probability and log odds of every admissible label"""
        inv, can, ok, _, _ = [t.numpy() for t in M.stack({'a': T}, ['a'])]; n, l = np.where(ok); p = m.predict_proba(rows(inv, can, n, l, learned(T)))[:, 1]; a = np.full(ok.shape, -30.); b = a.copy(); a[n, l] = np.log(p + 1e-6); b[n, l] = np.log(p + 1e-3) - np.log(1 - p + 1e-3); return a, b
    return pr
def dec(m, T, u, un, e=None, bs=50, **kw):
    o = []; i = 0; a = float(torch.exp(m.la))
    with torch.no_grad():
        for b in range(0, len(T), bs): it = T[b:b + bs]; n = sum(len(d['y']) for d in it); o.append(m(M.Graph(it, u[i:i + n] + (0 if e is None else e[i:i + n] / a), np.repeat(un[None], n, 0), kinds=(0,)), **kw).numpy()); i += n
    return np.concatenate(o)
def save(R): pickle.dump(R, open(OUT + f'r3_{MODE}_{sd}.pkl', 'wb'))
class Votes(M.Reliability):
    def forward(s, g, all=False, iters=None):
        U_ = g.U * torch.exp(s.la) + s.bu * g.un
        if g.k == 0: return [U_] if all else U_
        B = U_.index_put((g.ec, g.el), s.weights(g), accumulate=True); return [U_, B] if all else B
RF.Z.full = RF.full
if MODE == 'repair':
    US = {s: fi[g][s][0] for g, f in enumerate(cv.FOLDS) for s in f}; UN = {s: fi[g][s][1] for g, f in enumerate(cv.FOLDS) for s in f}; old = M.Reliability; M.Reliability = Votes; vo = M.fit_reliability(D, tr, US, UN, seed=sd, gkw=KW, edge=False); M.Reliability = old
    ls, gbf, ebf = label_scoring(), Z.gbm_law(D, tr, sd), Z.et_law(D, tr, sd); print('models', round(time.time() - t0), flush=True); R = dict(share={}, single=[])
    def answers(T, c, P):
        n = len(c); C = np.cumsum([len(d['y']) for d in T])[:-1]; o = {'claimed': c}
        for pi in (.9, .99):
            e = np.zeros((n, NL)); e[np.arange(n), c] = lam(pi); o[f'PARITY|{pi}'] = dec(fr, T, P['u'], P['un'], e).argmax(1); o[f'Votes|{pi}'] = dec(vo, T, P['u'], P['un'], e).argmax(1); o[f'Scorer|{pi}'] = (P['u'] * la + e).argmax(1)
            for q in RF.TT:
                for k in ('LightGBM + laws', 'ExtraTrees + laws', 'Pairs a', 'Pairs b'): o[f'{k}|T{q}|{pi}'] = (P[k] / q + e).argmax(1)
        for q in RF.TH: o[f'Rule|{q}'] = np.concatenate([RF.rule(d, a, q)[0] for d, a in zip(T, np.split(c, C))])
        return o
    def scores(T, s): u, un = M.score_trees(sc, {s: T}, s); a, b = ls(T); return {'u': u, 'un': un, 'LightGBM + laws': gbf({s: T}, s), 'ExtraTrees + laws': ebf({s: T}, s), 'Pairs a': a, 'Pairs b': b}
    for j, s in enumerate(E):
        T = E[s][:60]; y = yv(T); n = len(y); P = scores(T, s); cov = np.concatenate([[covered(d, v) for v in range(len(d['y']))] for d in T]); r = np.random.default_rng([sd, 12, j])
        for kind in ('unit', 'label'):
            for p in (0., .01, .02, .05, .1, .2, .3):
                if kind == 'label' and p == 0: continue
                c = y.copy()
                for i in np.where(r.random(n) < p)[0]:
                    a = [l for l in np.where(LQ == LQ[y[i]])[0] if l != y[i]] if kind == 'unit' else list(np.where(LQ != LQ[y[i]])[0])
                    if a: c[i] = r.choice(a)
                bad = c != y
                for m, z in answers(T, c, P).items(): fl = z != c; R['share'][(kind, p, m, s)] = (float((z == y).mean()), float((z == y)[cov].mean()), int((fl & bad).sum()), int((fl & ~bad).sum()), int((z == y)[bad].sum()), int(bad.sum()), n)
        T = E[s][60:100]; y = yv(T); P = scores(T, s); c = y.copy(); cat = np.full(len(y), -1); i0 = 0
        for d in T:
            k = [i for i in range(len(d['y'])) if (LQ == LQ[d['y'][i]]).sum() > 1]; i = r.choice(k); lb = d['y'].copy(); lb[i] = r.choice([l for l in np.where(LQ == LQ[lb[i]])[0] if l != lb[i]]); c[i0 + i] = lb[i]; cat[i0 + i] = theory.Code(d['ck'], d['y']).category(lb, i); i0 += len(lb)
        R['single'].append(dict(system=s, cat=cat, y=y, claim=c, fix={m: z for m, z in answers(T, c, P).items()})); print(sd, s, round(time.time() - t0), flush=True); save(R)
elif MODE == 'field':
    from robust import FN
    ls, gbf, etf = label_scoring(), Z.gbm_law(D, tr, sd), Z.et(D, tr, sd); print('models', round(time.time() - t0), flush=True); R = {}; N = 16
    COND = {'gain': [.01, .02, .05, .1], 'noise': [.02, .05, .1, .2], 'skew': [1, 2, 4, 8], 'hold': [.1, .2, .4, .6], 'drop': [0., .3, .5, .7], 'merge': [2, 4]}
    def separate(B, y, r):
        """each channel as a device of its own: calibration error and reading noise (0.3 K and 0.1 K, 2 and 0.5 points of humidity, 1 % and 0.3 % of the value otherwise)"""
        o = []
        for b, l in zip(B, y):
            q = LAB[l][0]
            if q in ('T', 'Td'): b = b + .3 * r.standard_normal() + .1 * r.standard_normal(len(b))
            elif q == 'RH': b = np.clip(b + 2 * r.standard_normal() + .5 * r.standard_normal(len(b)), 0, 100)
            else: b = b * (1 + .01 * r.standard_normal()) * (1 + .003 * r.standard_normal(len(b)))
            o.append(b)
        return np.array(o)
    def ev(s, kind, v, T):
        y = yv(T); k = np.concatenate([d.get('own', np.ones(len(d['y']), bool)) for d in T]); u, un = M.score_trees(sc, {s: T}, s); P = {'Scorer': u, 'PARITY': dec(fr, T, u, un), 'Pairs + learned weights': ls(T)[0], 'LightGBM + laws': gbf({s: T}, s), 'ExtraTrees': etf({s: T}, s)}
        for n, p in P.items(): R[(s, kind, v, n)] = (float((p.argmax(1) == y)[k].mean()), (p.argmax(1) == y)[k] if kind in ('clean', 'separate') else None)
        if kind in ('clean', 'separate'): R[(s, kind, v, 'covered')] = np.concatenate([[covered(d, i) for i in range(len(d['y']))] for d in T])[k]
    for j, s in enumerate(E):
        r = np.random.default_rng([sd, 121, j]); A, C = [], []
        for _ in range(48):
            d = data.draw(S[s], r); q = dict(d); q['X'] = np.array([data.sig(to_unit(l, b)) for l, b in zip(d['y'], separate(d['B'], d['y'], r))]); A.append(build.finish(dict(d), EQ)); C.append(build.finish(q, EQ))
        cv_ = [np.array([covered(d, i) for i in range(len(d['y']))]) for d in A]; ev(s, 'clean', None, A); ev(s, 'separate', None, C); R[(s, 'separate', None, 'covered')] = np.concatenate(cv_)
        for kind, vs in COND.items():
            for v in vs:
                T = []
                for _ in range(N):
                    if kind == 'drop': d = data.draw(S[s], r, drop=v, keep=2)
                    elif kind == 'merge': o = [s] + list(r.choice([x for x in E if x != s], v - 1, replace=False)); P = [data.draw(S[x], r) for x in o]; d = dict(X=np.concatenate([p['X'] for p in P]), y=np.concatenate([p['y'] for p in P]), dt=P[0]['dt'], own=np.concatenate([np.full(len(p['y']), i == 0) for i, p in enumerate(P)]))
                    else: d = data.draw(S[s], r); d['X'] = np.array([data.sig(to_unit(l, b)) for l, b in zip(d['y'], FN[kind](v)(d['B'], r))])
                    T.append(build.finish(d, EQ))
                ev(s, kind, v, T)
        print(sd, s, {n: (round(R[(s, 'clean', None, n)][0], 2), round(R[(s, 'separate', None, n)][0], 2)) for n in ('PARITY', 'Pairs + learned weights', 'Scorer')}, round(time.time() - t0), flush=True); save(R)
print('done')
