"""The second set of held-out systems in the tests of the decoder, of the law library, and of the repair. usage: exp_r9.py SEED"""
import sys; ARG = sys.argv[1]; sys.argv = ['x', ARG]
import os, time, pickle, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X, external2 as X2, baselines as Z, repair_fair as RF, lightgbm
from sklearn.ensemble import ExtraTreesClassifier
sd = int(ARG); t0 = time.time(); D = build.bank(sd); E = X2.bank(sd); sc, fr = X.models(sd); fi, _ = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); tr = data.SYSTEMS; KW = dict(kinds=(0,)); OUT = X.OUT; R = {}
US = {s: fi[g][s][0] for g, f in enumerate(cv.FOLDS) for s in f}; UN = {s: fi[g][s][1] for g, f in enumerate(cv.FOLDS) for s in f}; U = {s: M.score_trees(sc, E, s) for s in E}; yv = lambda s: np.concatenate([d['y'] for d in E[s]])
def soft(b): p = np.exp(b - b.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
def rec(n, s, b): p = soft(np.asarray(b, float)); R.setdefault(n, {})[s] = dict(y=yv(s), p=p.argmax(1), c=p.max(1))
def save(): pickle.dump(R, open(OUT + f'r2_added_{sd}.pkl', 'wb')); print(sd, round(time.time() - t0), {n: round(float(np.mean([(v['p'] == v['y']).mean() for v in r.values()])), 3) for n, r in R.items() if n not in ('library', 'repair', 'low')}, flush=True)
class Votes(M.Reliability):
    def forward(s, g, all=False, iters=None):
        U_ = g.U * torch.exp(s.la) + s.bu * g.un
        if g.k == 0: return [U_] if all else U_
        B = U_.index_put((g.ec, g.el), s.weights(g), accumulate=True); return [U_, B] if all else B
def fitnet(cls, **kw):
    old = M.Reliability; M.Reliability = cls; m = M.fit_reliability(D, tr, US, UN, seed=sd, gkw=KW, edge=False, **kw); M.Reliability = old; return m
vo = fitnet(Votes); one = fitnet(M.Reliability, iters=1)
for s in E: rec('Votes', s, M.decode(vo, E, s, *U[s], **KW)); rec('One round', s, M.decode(one, E, s, *U[s], **KW)); rec('PARITY', s, M.decode(fr, E, s, *U[s], **KW)); rec('Scorer', s, U[s][0])
save()
def learned(w):
    n = sum(len(d['y']) for d in w); a = np.zeros((n, NL), np.float32); b = np.zeros((n, NL), np.float32)
    with torch.no_grad():
        g = M.Graph(w, np.zeros((n, NL)), np.zeros((n, NL)), kinds=(0,))
        if g.k: e = fr.weights(g).numpy(); ix = (g.ec.numpy(), g.el.numpy()); np.maximum.at(a, ix, e); np.add.at(b, ix, e)
    return np.stack([a, b], -1)
LE = {s: learned((E if s in E else D)[s]) for s in tr + list(E)}; fx = lambda DD, sy: np.concatenate([Z.cat(DD, sy, 'raw'), np.concatenate([LE[s].transpose(0, 2, 1).reshape(len(LE[s]), -1) for s in sy])], 1); FX, Y = fx(D, tr), Z.cat(D, tr, 'y')
gb = Z._l(sd).fit(FX, Y); et = ExtraTreesClassifier(300, min_samples_leaf=3, n_jobs=1, random_state=sd).fit(FX, Y)
for s in E: q = fx(E, [s]); rec('LightGBM + learned weights', s, Z.full(gb.predict_proba(q), gb.classes_)); rec('ExtraTrees + learned weights', s, Z.full(et.predict_proba(q), et.classes_))
save()
def hand(w):
    n = sum(len(d['y']) for d in w); a = np.zeros((n, NL), np.float32); i = 0
    for d in w:
        for c in d['ck']:
            if laws.KIND[c['law']] == 0:
                v = np.exp(-.5 * (c['d'] / .03)**2 - c['s'] / .05)
                for k, l in c['m']: a[i + k, l] = max(a[i + k, l], v)
        i += len(d['y'])
    return a[..., None]
rows = lambda inv, can, n, l, f: np.concatenate([M._rows(inv, can, n, l), f[n, l]], 1).astype(np.float32)
for nm, FE in (('Pairs + fit', {s: hand((E if s in E else D)[s]) for s in tr + list(E)}), ('Pairs + learned weights', LE)):
    inv, can, ok, y, w = [t.numpy() for t in M.stack(D, tr)]; f = np.concatenate([FE[s] for s in tr]); ok = ok.copy(); ok[np.arange(len(y)), y] = True; ok &= np.isin(np.arange(NQ), LQ[y])[LQ][None]
    r = np.random.default_rng(sd); n, l = np.where(ok); t = l == y[n]; k = t | (r.random(len(n)) < 8 / np.maximum(ok.sum(1)[n] - 1, 1)) | (f[n, l].max(1) > 0) & (r.random(len(n)) < .5); n, l, t = n[k], l[k], t[k]; m = ExtraTreesClassifier(300, min_samples_leaf=5, n_jobs=1, random_state=sd).fit(rows(inv, can, n, l, f), t, sample_weight=w[n])
    for s in E: inv, can, ok, y, _ = [t.numpy() for t in M.stack(E, [s])]; n, l = np.where(ok); q = np.full(ok.shape, -30.); q[n, l] = np.log(m.predict_proba(rows(inv, can, n, l, FE[s]))[:, 1] + 1e-6); rec(nm, s, q)
    save()
EI = [i for i in range(laws.NLAW) if laws.KIND[i] == 0]; r = np.random.default_rng(sd); R['library'] = {}
for k in (0, 6, 12, 17, 23):
    for rep in range(1 if k in (0, 23) else 6):
        m = set(r.choice(EI, k, replace=False).tolist())
        for s in E: R['library'][(k, rep, s)] = float((M.decode(fr, E, s, *U[s], kinds=(0,), law_mask=m).argmax(1) == yv(s)).mean())
save(); lam = lambda pi: np.log(pi / ((1 - pi) / 65))
def dec(T, u, un, e, bs=50):
    o = []; i = 0
    with torch.no_grad():
        for b in range(0, len(T), bs): it = T[b:b + bs]; n = sum(len(d['y']) for d in it); o.append(fr(M.Graph(it, u[i:i + n] + e[i:i + n] / float(torch.exp(fr.la)), np.repeat(un[None], n, 0), kinds=(0,))).numpy()); i += n
    return np.concatenate(o)
RF.Z.full = RF.full; gbf, ebf = Z.gbm_law(D, tr, sd), Z.et_law(D, tr, sd); R['repair'], R['low'] = {}, {}; la = float(torch.exp(fr.la))
for j, s in enumerate(E):
    T = E[s][:60]; y = np.concatenate([d['y'] for d in T]); n = len(y); C = np.cumsum([len(d['y']) for d in T])[:-1]; u, un = U[s][0][:n], U[s][1]; g_, e_ = gbf({s: T}, s), ebf({s: T}, s); r = np.random.default_rng([sd, 78, 100 + j])
    cov = np.concatenate([[any(laws.KIND[c['law']] == 0 and all(d['y'][i] == l for i, l in c['m']) and v in [i for i, _ in c['m']] for c in d['ck']) for v in range(len(d['y']))] for d in T])
    for kind in ('unit', 'label'):
        for p in (0., .01, .02, .05, .1, .2, .3):
            c = y.copy(); h = r.random(n) < p
            for i in np.where(h)[0]:
                a = [l for l in np.where(LQ == LQ[y[i]])[0] if l != y[i]] if kind == 'unit' else list(np.where(LQ != LQ[y[i]])[0])
                if a: c[i] = r.choice(a)
            e = np.zeros((n, NL)); e[np.arange(n), c] = lam(.9); e2 = e / lam(.9) * lam(.99); o = {'claimed': c, 'PARITY': dec(T, u, un, e).argmax(1), 'PARITY 0.99': dec(T, u, un, e2).argmax(1), 'Scorer': (u * la + e).argmax(1), 'Scorer 0.99': (u * la + e2).argmax(1)}
            for q in RF.TT: o[f'LightGBM + laws T{q}'] = (g_ / q + e).argmax(1); o[f'ExtraTrees + laws T{q}'] = (e_ / q + e).argmax(1)
            for q in (1.5, 2): o[f'LightGBM + laws T{q} 0.99'] = (g_ / q + e2).argmax(1)
            for q in RF.TH: o[f'Law check {q}'] = np.concatenate([RF.rule(d, a, q)[0] for d, a in zip(T, np.split(c, C))])
            hit = c != y; R['repair'].update({(kind, p, m, s): ((z == y).mean(), (z == y)[cov].mean() if cov.any() else np.nan, (z == y)[hit].mean() if hit.any() else np.nan, (z == y)[~hit].mean()) for m, z in o.items()})
save(); print({(k, p): {m: round(100 * float(np.mean([R['repair'][(k, p, m, s)][0] for s in E])), 1) for m in ('claimed', 'PARITY', 'Scorer', 'Law check 0.06', 'LightGBM + laws T1', 'LightGBM + laws T1.5')} for k in ('unit', 'label') for p in (.01, .1, .2)}); print('done')
