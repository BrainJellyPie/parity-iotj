"""Sensor ranges and fits of the laws under the published labels, in the windows of exp_r2.py audit. usage: exp_r7.py audit SEED"""
import sys; ARG = sys.argv[1:]; sys.argv = ['x', ARG[1]]
import os, time, pickle, zipfile, glob, re, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X, baselines as Z, published_units as PU, repair_fair as RF
from data import F as num, DATA
OUT = RF.OUT; EQ = X.EQ; mode, sd = ARG[0], int(ARG[1]); t0 = time.time(); F = cv.FOLDS; W = data.W; XS = list(X.load())
L26 = [s for s in data.SYSTEMS if s not in data.NOLAW + ['Beijing']] + RF.LAWX; yv = lambda w: np.concatenate([d['y'] for d in w]); LAM = {p: np.log(p / ((1 - p) / 65)) for p in (.9, .99, .999)}
def soft(b): p = np.exp(b - b.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
def save(o): pickle.dump(o, open(OUT + f'r2_range_{sd}.pkl', 'wb'))
def dec(m, T, U, un, E, bs=50):
    o = []; i = 0
    with torch.no_grad():
        for b in range(0, len(T), bs): it = T[b:b + bs]; n = sum(len(d['y']) for d in it); o.append(m(M.Graph(it, U[i:i + n] + E[i:i + n] / float(torch.exp(m.la)), np.repeat(un[None], n, 0), kinds=(0,))).numpy()); i += n
    return np.concatenate(o)
D = build.bank(sd); E_ = X.bank(sd); fi, inn = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); fs, fr = X.models(sd); FO = F + [XS]
def trees(g): return None
def trees_(g): return fs if g == len(F) else M.fit_trees(D, [s for s in data.SYSTEMS if s not in F[g]], seed=sd)
def ev(cl, n, lam, C):
    E = np.zeros((n, NL)); c = np.asarray(cl); k = c >= 0; E[np.arange(n)[k], c[k]] = lam; return E
if mode == 'audit':
    S = {**data.load(), **X.load()}; R = {}; rec = {}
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
        sc = trees(g); net = fr if g == len(F) else MS[g]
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
            k = 0; Q = {}
            for d in T:
                n = len(d['y']); mt = meta[k:k + n]; k += n; rec_ = [m[2] for m in mt]
                for a_, m in enumerate(mt):
                    ok = bool(d['ok'][a_, m[2]]) if m[2] >= 0 else None; fit = [abs(c['d']) + c['s'] for c in d['ck'] if laws.KIND[c['law']] == 0 and any(v == a_ for v, _ in c['m']) and all(rec_[v] == l for v, l in c['m'])]; Q.setdefault(m, []).append((ok, min(fit) if fit else np.inf))
            R[s] = Q; save(R)
import collections; Z = {}
for s, q in R.items():
    for m, v in q.items(): Z.setdefault((s, m), []).extend(v)
n = 0; con = 0; fl = []
for (s, m), v in Z.items():
    if m[2] < 0: continue
    n += 1; out_ = np.mean([not o for o, _ in v]); f = np.median([x for _, x in v]); bad = m[1] != m[2] or s == 'Campus Lab total' and m[3] == 'PF total' or s == 'Microgrid' and m[3] == 'SOC'
    if out_ > .05 or bad: fl.append((s, m[3], LAB[m[2]], 'faulty' if bad else 'correct', round(float(out_), 2), round(float(f), 3)))
    con += (not bad) and f <= .05
print('labels', n, 'correct labels confirmed by a law within 5 %', con); [print('  ', x) for x in fl]; print('done')
