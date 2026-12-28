"""Check of the published labels by the classifiers that receive the laws, in the windows of exp_r2.py audit, exp_r10.py, and exp_r8.py. usage: exp_r13.py audit SEED"""
import sys; ARG = sys.argv[1:]; sys.argv = ['x', ARG[1]]
import collections, os, time, pickle, zipfile, glob, re, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X, baselines as Z, published_units as PU, repair_fair as RF
from data import F as num, DATA
OUT = RF.OUT; EQ = X.EQ; mode, sd = ARG[0], int(ARG[1]); t0 = time.time(); F = cv.FOLDS; W = data.W; XS = list(X.load())
L26 = [s for s in data.SYSTEMS if s not in data.NOLAW + ['Beijing']] + RF.LAWX; yv = lambda w: np.concatenate([d['y'] for d in w]); LAM = {p: np.log(p / ((1 - p) / 65)) for p in (.9, .99, .999)}
def soft(b): p = np.exp(b - b.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
def save(o): pickle.dump(o, open(OUT + f'r4_published_{sd}.pkl', 'wb'))
def dec(m, T, U, un, E, bs=50):
    o = []; i = 0
    with torch.no_grad():
        for b in range(0, len(T), bs): it = T[b:b + bs]; n = sum(len(d['y']) for d in it); o.append(m(M.Graph(it, U[i:i + n] + E[i:i + n] / float(torch.exp(m.la)), np.repeat(un[None], n, 0), kinds=(0,))).numpy()); i += n
    return np.concatenate(o)
D = build.bank(sd); E_ = X.bank(sd); fi, inn = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); fs, fr = X.models(sd); FO = F + [XS]
from sklearn.ensemble import ExtraTreesClassifier
from scipy.io import netcdf_file
import external2 as X2
RF.Z.full = RF.full; Z.et_law = Z.skl(lambda q: ExtraTreesClassifier(300, min_samples_leaf=3, n_jobs=1, random_state=q), 'law')
def learned(w, net):
    n = sum(len(d['y']) for d in w); a = np.zeros((n, NL), np.float32); b = np.zeros((n, NL), np.float32)
    with torch.no_grad():
        g = M.Graph(w, np.zeros((n, NL)), np.zeros((n, NL)), kinds=(0,))
        if g.k: e = net.weights(g).numpy(); ix = (g.ec.numpy(), g.el.numpy()); np.maximum.at(a, ix, e); np.add.at(b, ix, e)
    return np.stack([a, b], -1)
rows = lambda inv, can, n, l, f: np.concatenate([M._rows(inv, can, n, l), f[n, l]], 1).astype(np.float32)
def pairwise(tr, net):
    """training as in exp_r5.py and exp_r12.py"""
    f = np.concatenate([learned(D[s], net) for s in tr]); inv, can, ok, y, w = [t.numpy() for t in M.stack(D, tr)]; ok = ok.copy(); ok[np.arange(len(y)), y] = True; ok &= np.isin(np.arange(NQ), LQ[y])[LQ][None]
    r = np.random.default_rng(sd); n, l = np.where(ok); t = l == y[n]; k = t | (r.random(len(n)) < 8 / np.maximum(ok.sum(1)[n] - 1, 1)) | (f[n, l].max(1) > 0) & (r.random(len(n)) < .5); n, l, t = n[k], l[k], t[k]; m = ExtraTreesClassifier(300, min_samples_leaf=5, n_jobs=1, random_state=sd).fit(rows(inv, can, n, l, f), t, sample_weight=w[n])
    def pr(T):
        inv, can, ok, _, _ = [t.numpy() for t in M.stack({'a': T}, ['a'])]; n, l = np.where(ok); p = m.predict_proba(rows(inv, can, n, l, learned(T, net)))[:, 1]; a = np.full(ok.shape, -30.); b = a.copy(); a[n, l] = np.log(p + 1e-6); b[n, l] = np.log(p + 1e-3) - np.log(1 - p + 1e-3); return a, b
    return pr
def scorers(g):
    tr = data.SYSTEMS if g == len(F) else [s for s in data.SYSTEMS if s not in F[g]]; net = fr if g == len(F) else MS[g]; pw = pairwise(tr, net); et = Z.et_law(D, tr, sd)
    def f(T): a, b = pw(T); return {'Pairs a': a, 'Pairs b': b, 'ExtraTrees + laws': et({'a': T}, 'a')}
    return f
def posteriors(P, cl):
    n = len(cl); o = {}
    for pi in (.9, .99):
        e = ev(cl, n, LAM[pi], None)
        for k, p in P.items():
            for q in RF.TT: o[(k, q, pi)] = soft(p / q + e).astype(np.float32)
    return o
def trees(g): return fs if g == len(F) else M.fit_trees(D, [s for s in data.SYSTEMS if s not in F[g]], seed=sd)
def ev(cl, n, lam, C):
    E = np.zeros((n, NL)); c = np.asarray(cl); k = c >= 0; E[np.arange(n)[k], c[k]] = lam; return E
if mode == 'audit':
    S = {**data.load(), **X.load()}; R = {}; rec = {}; SAVED = pickle.load(open(OUT + f'r1_audit_{sd}.pkl', 'rb'))
    def sites_of(s):
        """[(site, [(true label, recorded label or -1, factor from base-unit value to published value, name)])]"""
        o = []
        if s == 'Macapa Station':
            m = X.macapa()[list(X.HEAD)]; u = {'T': 'degC', 'Td': 'degC', 'RH': '%', 'p': 'hPa', 'v': 'm/s'}
            return [(dict(dt=3600., active=None, ch=[(X.HEAD[k][0], m[k].values.astype(float), 0) for k in X.HEAD]), [(LI[(X.HEAD[k][0], u[X.HEAD[k][0]])], LI[(X.PUBL[k], u[X.PUBL[k]])], 1., k) for k in X.HEAD], True)]
        for t in S[s]:
            c = []
            for q, _, gr in t['ch']:
                l = PU.unit(s, q); r, f, n = l, 1., q
                if s == 'Air Quality' and q == 'e': r = -1
                if s == 'Microgrid' and q == 'SOC': f = 10.
                if s == 'Hybrid Car' and q == 'tau' and gr == 2: f = 1 / 2.478
                c.append((l, r, f, n))
            o.append((t, c, False))
        if s == 'Campus Lab':
            o = o[:]; tot = []
            for p in sorted(glob.glob(DATA + 'z17107426/*.xlsx')):
                x = pd.read_excel(p); tot.append((dict(dt=180., active=num(x.I_A) > .05, ch=[('V', num(x.volt_A), 0), ('P', num(x.P_T), 9), ('Q', num(x.Q_T), 9), ('PF', num(x.FP_T), 9), ('f', num(x.Frec), 0)]), [(LI[('V', 'V')],) * 2 + (1., 'V tot'), (LI[('P', 'kW')],) * 2 + (1., 'P total'), (LI[('Q', 'kvar')],) * 2 + (1., 'Q total'), (LI[('PF', 'frac')],) * 2 + (1., 'PF total'), (LI[('f', 'Hz')],) * 2 + (1., 'f tot')], True))
            rec['Campus Lab total'] = tot
        return o
    jobs = {s: sites_of(s) for s in S}; jobs = {**jobs, **rec}
    for g, f in enumerate(FO):
        sg = scorers(g); print('models', g, round(time.time() - t0), flush=True)
        for s in [j for j in jobs if j in f or j.replace(' total', '') in f]:
            r = np.random.default_rng([sd, 4200, list(jobs).index(s)]); T, meta = [], []; tries = 0
            while len(T) < 60 and tries < 20000:
                tries += 1; t, c, pub = jobs[s][r.integers(len(jobs[s]))]; n = len(t['ch'][0][1])
                if n < W: continue
                i = r.integers(0, n - W + 1)
                if t['active'] is not None and np.asarray(t['active'])[i:i + W].mean() < .3: continue
                x = np.array([v[i:i + W] for _, v, _ in t['ch']], float); bad = ~np.isfinite(x)
                if bad.mean(1).max() > .1: continue
                for a in np.where(bad.any(1))[0]: k = np.arange(W); x[a, bad[a]] = np.interp(k[bad[a]], k[~bad[a]], x[a, ~bad[a]])
                x = np.array([data.sig((v if pub else to_unit(q[0], v)) * q[2]) for v, q in zip(x, c)]); p = r.permutation(len(c))
                T.append(build.finish(dict(X=x[p], y=np.array([c[a][0] for a in p]), dt=t['dt']), EQ)); meta += [(a, c[a][0], c[a][1], c[a][3]) for a in p]
            cl = [m[2] for m in meta]; o = posteriors(sg(T), cl); a = collections.defaultdict(list)
            for k, m in enumerate(meta): a[m].append(k)
            old = SAVED[s]['meta']; assert len(old) == len(meta) and all(tuple(x) == tuple(z) for x, z in zip(old, meta)), s                                   # the same windows as in exp_r2.py audit
            R[('first', s)] = {m: {k: v[ix].mean(0) for k, v in o.items()} for m, ix in a.items()}; z = {m: v[('Pairs a', 1, .9)] for m, v in R[('first', s)].items() if m[2] >= 0}; print(s, len(T), 'rejected', [(m[3], LAB[m[2]], LAB[p.argmax()], round(float(p[m[2]]), 2), m[1] != m[2]) for m, p in z.items() if p.argmax() != m[2]], round(time.time() - t0), flush=True); save(R)
    # the full models of the last pass label the held-out systems
    S = X2.load(); SV2 = pickle.load(open(OUT + f'r2_audit2_{sd}.pkl', 'rb'))
    UN_ = {'Shabakty Lake': dict(VPD='kPa', p='kPa'), 'Encanto Golf Course': dict(VPD='kPa', e='kPa'), 'South Greenland': dict(VPD='kPa', e='kPa'), 'Loobos Forest': dict(p='kPa'), 'Mato Grosso Fluxes': dict(p='kPa', RH='frac'), 'Saline Farmland': dict(VPD='kPa', p='kPa'), 'Charging Laboratory': dict(P='kW', Q='kvar'), 'Compressor Heat Recovery': dict(flow='L/min', P='kW')}
    SKIP = {('Mato Grosso Fluxes', 'G'), ('Laboratory Building', 'flow')}                      # published in a unit that the vocabulary does not contain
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
        lb = np.array([m[3] for m in meta]); cl = [m[3] if m[4] else -1 for m in meta]; o = posteriors(sg(T), cl); keys = sorted({m for m in meta if m[4]}, key=str); assert set(keys) == set(SV2[s]) and all(SV2[s][m]['n'] == sum(q == m for q in meta) for m in keys), s
        R[('added', s)] = {m: {k: v[[a for a, q in enumerate(meta) if q == m]].mean(0) for k, v in o.items()} for m in keys}; print(s, len(T), 'rejected', [(m[1], LAB[m[3]], LAB[v[('Pairs a', 1, .9)].argmax()], round(float(v[('Pairs a', 1, .9)][m[3]]), 2)) for m, v in R[('added', s)].items() if v[('Pairs a', 1, .9)].argmax() != m[3]], round(time.time() - t0), flush=True); save(R)
    u = {'T': 'degC', 'Td': 'degC', 'RH': '%', 'p': 'hPa', 'v': 'm/s'}; K = list(X.HEAD); true = np.array([LI[(X.HEAD[k][0], u[X.HEAD[k][0]])] for k in K]); pub = np.array([LI[(X.PUBL[k], u[X.PUBL[k]])] for k in K])
    for q, f in enumerate(sorted(glob.glob(data.DATA + 'inmet/*.nc'))):
        h = netcdf_file(f, mmap=False); x = np.array([h.variables[k][:].astype(float) for k in K]); x[x < -900] = np.nan; r = np.random.default_rng([sd, 6100 + q]); T = []; tries = 0
        while len(T) < 40 and tries < 200000:
            tries += 1; i = r.integers(0, x.shape[1] - W); z = x[:, i:i + W]
            if np.isfinite(z).mean(1).min() < .9: continue
            z = np.array([data.sig(np.interp(np.arange(W), np.where(np.isfinite(v))[0], v[np.isfinite(v)])) for v in z]); p = r.permutation(len(K)); T.append((p, build.finish(dict(X=z[p], y=true[p].copy(), dt=3600.), X.EQ)))
        Tq = [d for _, d in T]; pm = np.concatenate([p for p, _ in T]); o = posteriors(sg(Tq), pub[pm]); nm = os.path.basename(f)[:-15]; R[('archive', nm)] = dict(true=true, pub=pub, P={k: np.array([v[pm == a].mean(0) for a in range(12)]) for k, v in o.items()}); g = R[('archive', nm)]['P'][('Pairs a', 1, .9)].argmax(1); print(nm, len(T), 'rejected', int(((g != pub) & (pub != true)).sum()), 'corrected', int(((g == true) & (pub != true)).sum()), 'others rejected', int(((g != pub) & (pub == true)).sum()), round(time.time() - t0), flush=True); save(R)
print('done', round(time.time() - t0))
