"""Full enumeration on twelve further training systems with laws. usage: exp_r12h.py exact SEED
exact: label probabilities by full enumeration against messages, with one common weight for all channels of a match"""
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
def save(R): pickle.dump(R, open(OUT + f'r3_{MODE}cv_{sd}.pkl', 'wb'))
class Votes(M.Reliability):
    def forward(s, g, all=False, iters=None):
        U_ = g.U * torch.exp(s.la) + s.bu * g.un
        if g.k == 0: return [U_] if all else U_
        B = U_.index_put((g.ec, g.el), s.weights(g), accumulate=True); return [U_, B] if all else B
RF.Z.full = RF.full
if MODE == 'exact':
    R = {}; LIM = 2e7
    def loopy(g, U, w, it, damp=.3):
        m = torch.zeros(len(w)); ew = torch.expm1(w)
        for _ in range(it):
            B = U.index_put((g.ec, g.el), m, accumulate=True); p = torch.exp(B[g.ec, g.el] - torch.logsumexp(B, 1)[g.ec]).clamp(1e-6, 1 - 1e-6); lp = torch.nn.functional.logsigmoid(torch.log(p) - torch.log1p(-p) - m); t = torch.zeros(g.k).index_add(0, g.ek, lp); m = damp * m + (1 - damp) * torch.log1p(torch.exp(t[g.ek] - lp) * ew)
        return U.index_put((g.ec, g.el), m, accumulate=True).numpy()
    MS_ = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); FG = {s: g for g, f in enumerate(cv.FOLDS) for s in f}
    for s in ('Solar Heat', 'Trough Plant', 'Hydraulic Rig', 'Hybrid Car', 'Transformer', 'Port', 'Microgrid', 'Office Plug', 'Campus Lab', 'Steppe Station', 'Flux Tower', 'Evaporative AHU'):
        fr = MS_[FG[s]]; T = D[s][:50]; u, un = fi[FG[s]][s]; u = u[:sum(len(d['y']) for d in T)]; i = 0; o = []
        for d in T:
            n = len(d['y'])
            with torch.no_grad():
                g = M.Graph([d], u[i:i + n], np.repeat(un[None], n, 0), kinds=(0,)); U = g.U * torch.exp(fr.la) + fr.bu * g.un; i += n
                if g.k == 0: continue
                w = fr.weights(g); wm = torch.full((g.k,), 99.).scatter_reduce(0, g.ek, w, 'amin'); pa = fr(g).numpy()
            ec, el, ek = g.ec.numpy(), g.el.numpy(), g.ek.numpy(); y = d['y']; mm = [[(int(a), int(b)) for a, b in zip(ec[ek == k], el[ek == k])] for k in range(g.k)]
            for th in (.05, .1, .2, .5, 1., 2., 4.):                            # matches below the threshold are left out of all variants alike
                keep = [k for k in range(g.k) if wm[k] > th and len({a for a, _ in mm[k]}) == len(mm[k])]; st = [sorted({b for k in keep for a, b in mm[k] if a == v}) for v in range(n)]; sz = [len(x) + 1 for x in st]; tot = float(np.prod([float(x) for x in sz]))
                if tot <= LIM: break
            on = torch.zeros(g.k); on[keep] = 1.; ws = (wm * on)[g.ek]
            with torch.no_grad(): B = {'one': loopy(g, U, ws, 1, 0.), 'six': loopy(g, U, ws, 6), 'thirty': loopy(g, U, ws, 30), 'none': loopy(g, U, ws * 0, 1), 'PARITY': pa}
            wm = wm.numpy(); U = U.numpy().astype(float); U -= U.max(1, keepdims=True)
            row = dict(y=y, size=tot, th=th, n=n, **{k: b.argmax(1) for k, b in B.items()}, cov=np.array([covered(d, v) for v in range(n)]))
            if tot <= LIM:
                J = np.zeros(sz, np.float32)
                for v in range(n):
                    rest = np.setdiff1d(np.arange(NL), st[v]); a = np.append(U[v, st[v]], np.logaddexp.reduce(U[v, rest])); J += a.reshape([-1 if q == v else 1 for q in range(n)]).astype(np.float32)
                for k in keep:
                    ix = [slice(None)] * n
                    for a, b in mm[k]: ix[a] = st[a].index(b)
                    J[tuple(ix)] += wm[k]
                P = np.exp(J - J.max()); P /= P.sum(); ex = []
                for v in range(n):
                    q = P.sum(tuple(a for a in range(n) if a != v)); rest = np.setdiff1d(np.arange(NL), st[v]); f = np.zeros(NL); f[st[v]] = q[:-1]; z = np.exp(U[v, rest] - U[v, rest].max()); f[rest] = q[-1] * z / z.sum(); ex.append(f)
                row['exact'] = np.array(ex).argmax(1)
            o.append(row)
        R[s] = o; k = [q for q in o if 'exact' in q]; print(sd, s, len(o), 'enumerated', len(k), {m: round(100 * float(np.mean(np.concatenate([q[m] == q['y'] for q in k]))), 1) for m in ('exact', 'none', 'one', 'six', 'thirty', 'PARITY')} if k else '', 'threshold', np.round(np.quantile([q['th'] for q in o], [.5, .9]), 2), 'median size', f"{np.median([q['size'] for q in o]):.1e}", round(time.time() - t0), flush=True); save(R)
print('done')
