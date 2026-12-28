"""Trees that score pairs of a channel and a label, with the evidence of the laws as further inputs. usage: exp_r5.py SEED"""
import sys, os, time, pickle, numpy as np, torch, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X
from sklearn.ensemble import ExtraTreesClassifier
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); sd = int(sys.argv[1]); t0 = time.time(); F = cv.FOLDS; XS = list(X.load()); D = build.bank(sd); E = X.bank(sd); A = {**D, **E}; MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); fr = X.models(sd)[1]; R = {}
def hand(w):
    """the fixed fit score that the tree ensembles with laws receive"""
    n = sum(len(d['y']) for d in w); a = np.zeros((n, NL), np.float32); i = 0
    for d in w:
        for c in d['ck']:
            if laws.KIND[c['law']] == 0:
                v = np.exp(-.5 * (c['d'] / .03)**2 - c['s'] / .05)
                for k, l in c['m']: a[i + k, l] = max(a[i + k, l], v)
        i += len(d['y'])
    return a[..., None]
def learned(w, net):
    n = sum(len(d['y']) for d in w); a = np.zeros((n, NL), np.float32); b = np.zeros((n, NL), np.float32)
    with torch.no_grad():
        g = M.Graph(w, np.zeros((n, NL)), np.zeros((n, NL)), kinds=(0,))
        if g.k: e = net.weights(g).numpy(); ix = (g.ec.numpy(), g.el.numpy()); np.maximum.at(a, ix, e); np.add.at(b, ix, e)
    return np.stack([a, b], -1)
HA = {s: hand(A[s]) for s in A}
def rows(inv, can, n, l, f): return np.concatenate([M._rows(inv, can, n, l), f[n, l]], 1).astype(np.float32)
def fit(tr, FE):
    inv, can, ok, y, w = [t.numpy() for t in M.stack(D, tr)]; f = np.concatenate([FE[s] for s in tr]); ok = ok.copy(); ok[np.arange(len(y)), y] = True; have = np.isin(np.arange(NQ), LQ[y]); ok &= have[LQ][None]
    r = np.random.default_rng(sd); n, l = np.where(ok); t = l == y[n]; k = t | (r.random(len(n)) < 8 / np.maximum(ok.sum(1)[n] - 1, 1)) | (f[n, l].max(1) > 0) & (r.random(len(n)) < .5); n, l, t = n[k], l[k], t[k]
    m = ExtraTreesClassifier(300, min_samples_leaf=5, n_jobs=2, random_state=sd).fit(rows(inv, can, n, l, f), t, sample_weight=w[n]); return m
def pred(m, s, FE):
    inv, can, ok, y, _ = [t.numpy() for t in M.stack(A, [s])]; n, l = np.where(ok); U = np.full(ok.shape, 0.); U[n, l] = m.predict_proba(rows(inv, can, n, l, FE[s]))[:, 1] + 1e-6; c = U / U.sum(1, keepdims=True); return dict(y=y, p=U.argmax(1), c=c.max(1))
for g in range(len(F) + 1):
    ext = g == len(F); te = XS if ext else F[g]; tr = [s for s in data.SYSTEMS if ext or s not in F[g]]; net = fr if ext else MS[g]; LE = {s: learned(A[s], net) for s in tr + list(te)}
    for nm, FE in (('Pairs + fit', HA), ('Pairs + learned weights', LE)):
        m = fit(tr, FE)
        for s in te: R.setdefault(nm, {})[s] = pred(m, s, FE)
    pickle.dump(R, open(OUT + f'r2_pairs_{sd}.pkl', 'wb')); print(sd, g, round(time.time() - t0), {n: round(float(np.mean([(v['p'] == v['y']).mean() for v in r.values()])), 3) for n, r in R.items()}, flush=True)
print('done')
