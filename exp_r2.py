"""Check of the published labels, errors shared by several channels, and channels outside the vocabulary. usage: exp_r2.py audit|low|foreign SEED"""
import sys; ARG = sys.argv[1:]; sys.argv = ['x', ARG[1]]
import os, time, pickle, zipfile, glob, re, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X, baselines as Z, published_units as PU, repair_fair as RF
from data import F as num, DATA
OUT = RF.OUT; EQ = X.EQ; mode, sd = ARG[0], int(ARG[1]); t0 = time.time(); F = cv.FOLDS; W = data.W; XS = list(X.load())
L26 = [s for s in data.SYSTEMS if s not in data.NOLAW + ['Beijing']] + RF.LAWX; yv = lambda w: np.concatenate([d['y'] for d in w]); LAM = {p: np.log(p / ((1 - p) / 65)) for p in (.9, .99, .999)}
def soft(b): p = np.exp(b - b.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
def save(o): pickle.dump(o, open(OUT + f'r1_{mode}_{sd}.pkl', 'wb'))
def dec(m, T, U, un, E, bs=50):
    o = []; i = 0
    with torch.no_grad():
        for b in range(0, len(T), bs): it = T[b:b + bs]; n = sum(len(d['y']) for d in it); o.append(m(M.Graph(it, U[i:i + n] + E[i:i + n] / float(torch.exp(m.la)), np.repeat(un[None], n, 0), kinds=(0,))).numpy()); i += n
    return np.concatenate(o)
D = build.bank(sd); E_ = X.bank(sd); fi, inn = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); fs, fr = X.models(sd); FO = F + [XS]
def trees(g): return fs if g == len(F) else M.fit_trees(D, [s for s in data.SYSTEMS if s not in F[g]], seed=sd)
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
            U, un = M.score_trees(sc, {s: T}, s); n = len(meta); cl = [m[2] for m in meta]; o = {}
            for pi, lam in LAM.items(): e = ev(cl, n, lam, None); o[('PARITY', pi)] = soft(dec(net, T, U, un, e)); o[('Scorer', pi)] = soft(U * float(torch.exp(net.la)) + e)
            o[('no record', 0)] = soft(dec(net, T, U, un, np.zeros((n, NL))))
            cc = np.split(np.array(cl), np.cumsum([len(d['y']) for d in T])[:-1]); ru = np.concatenate([RF.rule(d, np.where(c < 0, 0, c), .06)[0] for d, c in zip(T, cc)]); R[s] = dict(meta=meta, P={k: v.astype(np.float32) for k, v in o.items()}, rule=ru)
            a = {}
            for k, m in enumerate(meta): a.setdefault(m, []).append(k)
            print(s, len(T), {f'{m[3]}{m[0]}': (LAB[m[2]] if m[2] >= 0 else None, LAB[o[('PARITY', .9)][k].mean(0).argmax()], round(float(o[('PARITY', .9)][k].mean(0)[m[2]]), 2) if m[2] >= 0 else None) for m, k in a.items() if m[2] < 0 or o[('PARITY', .9)][k].mean(0)[m[2]] < .5 or m[1] != m[2]}, round(time.time() - t0), flush=True); save(R)
elif mode == 'low':
    R = {}; names = data.SYSTEMS + XS; KQ = [QI[q] for q in 'PQS']
    def kilo(y, r):
        """all power channels of the window are recorded in a unit that is wrong by the same factor"""
        c = y.copy(); k = [i for i in range(len(y)) if LQ[y[i]] in KQ]
        if len(k) < 2: return c
        for fac in r.permutation([1e3, 1e-3]):
            z = [[l for l in np.where(LQ == LQ[y[i]])[0] if abs(LA[l] / LA[y[i]] / fac - 1) < 1e-6] for i in k]
            if all(z):
                for i, a in zip(k, z): c[i] = a[0]
                return c
        return c
    for g, f in enumerate(FO):
        ext = g == len(F); tr = data.SYSTEMS if ext else [s for s in data.SYSTEMS if s not in f]; gbf = Z.gbm_law(D, tr, sd); net = fr if ext else MS[g]
        for s in f:
            T = (E_ if ext else D)[s]; U, un = M.score_trees(fs, E_, s) if ext else fi[g][s]; y = yv(T); n = len(y); C = np.cumsum([len(d['y']) for d in T])[:-1]; r = np.random.default_rng([sd, 79, names.index(s)]); gb = gbf({s: T}, s)
            cov = np.concatenate([[any(laws.KIND[c['law']] == 0 and all(d['y'][i] == l for i, l in c['m']) and v in [i for i, _ in c['m']] for c in d['ck']) for v in range(len(d['y']))] for d in T]); con = []
            for kind in ('unit', 'label'):
                for p in (0., .01, .02, .05):
                    c = y.copy(); h = r.random(n) < p
                    for i in np.where(h)[0]:
                        a = [l for l in np.where(LQ == LQ[y[i]])[0] if l != y[i]] if kind == 'unit' else list(np.where(LQ != LQ[y[i]])[0])
                        if a: c[i] = r.choice(a)
                    con.append((kind, p, c))
            con.append(('shifted columns', 1, np.concatenate([np.concatenate([a[:1], np.roll(a[1:], 1)]) for a in np.split(y, C)]))); con.append(('one factor for a meter', 1, np.concatenate([kilo(a, r) for a in np.split(y, C)])))
            for kind, p, c in con:
                o = {'claimed': c}
                for pi, lam in LAM.items():
                    e = ev(c, n, lam, None); o[f'PARITY {pi}'] = dec(net, T, U, un, e).argmax(1); o[f'Scorer {pi}'] = (U * float(torch.exp(net.la)) + e).argmax(1)
                    for q in (1, 1.5): o[f'LightGBM + laws T{q} {pi}'] = (gb / q + e).argmax(1)
                if kind != 'x': o['Rule'] = np.concatenate([RF.rule(d, a, .06)[0] for d, a in zip(T, np.split(c, C))])
                hit = c != y; R.update({(kind, p, m, s): ((z == y).mean(), (z == y)[cov].mean() if cov.any() else np.nan, (z == y)[hit].mean() if hit.any() else np.nan, (z == y)[~hit].mean() if (~hit).any() else np.nan, hit.mean()) for m, z in o.items()})
        save(R); print(sd, g, round(time.time() - t0), flush=True)
elif mode == 'foreign':
    A = {**data.load(), **X.load()}; site = lambda t, fo: dict(dt=t['dt'], active=t['active'], ch=t['ch'], fo=fo); H = {}
    j = pd.read_csv(DATA + 'x_jena/jena_climate_2009_2016.csv'); j = j[j['wv (m/s)'] >= 0]; H['Jena'] = [site(A['Jena'][0], [num(j[k])[::3] for k in ('H2OC (mmol/mol)', 'wd (deg)')])]
    a = pd.read_csv(DATA + 'x_appl/energydata_complete.csv'); H['Appliances'] = [site(t, [num(a[k])[::3] for k in ('Appliances', 'lights', 'Visibility', 'rv1')]) for t in A['Appliances']]
    q = pd.read_csv(DATA + 'x_airq/AirQualityUCI.csv', sep=';', decimal=',').replace(-200, np.nan).dropna(subset=['T', 'RH', 'AH']); H['Air Quality'] = [site(A['Air Quality'][0], [num(q[k]) for k in q.columns if k not in ('Date', 'Time', 'T', 'RH', 'AH') and not k.startswith('Unnamed') and k != 'NMHC(GT)'])]
    s = pd.read_csv(DATA + 'x_seoul/SeoulBikeData.csv', encoding='latin1'); H['Seoul Bike'] = [site(A['Seoul Bike'][0], [num(s[[x for x in s.columns if k in x][0]]) for k in ('Rented', 'Visibility', 'Rainfall', 'Snowfall')])]
    b = [pd.read_csv(p).dropna(subset=['TEMP', 'PRES', 'DEWP', 'WSPM']) for p in sorted(glob.glob(DATA + 'x_bj/in/**/PRSA_Data_*.csv', recursive=True))]; H['Beijing'] = [site(t, [num(x[k]) for k in ('PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3', 'RAIN')]) for t, x in zip(A['Beijing'], b)]
    t = pd.read_csv(DATA + 'x_steel/Steel_industry_data.csv', encoding='utf-8-sig'); H['Steel Plant'] = [site(A['Steel Plant'][0], [num(t['CO2(tCO2)']), num(t['NSM'])])]
    y1 = lambda k: np.loadtxt(DATA + f'x_hyd/{k}.txt').reshape(2205, 60, -1).mean(-1).reshape(-1)[::23]; H['Hydraulic Rig'] = [site(A['Hydraulic Rig'][0], [y1('VS1'), y1('CE'), y1('SE')])]
    z = zipfile.ZipFile(DATA + 'gasturb.zip'); H['Gas Turbine'] = [site(t, [num(x['CO']), num(x['NOX'])]) for t, x in zip(A['Gas Turbine'], [pd.read_csv(z.open(f'gt_{k}.csv')) for k in range(2011, 2016)])]
    for s, v in H.items():
        for t in v: assert all(len(x) == len(t['ch'][0][1]) for x in t['fo']), (s, [len(x) for x in t['fo']], len(t['ch'][0][1]))
    R = {}
    for g, f in enumerate(FO):
        hs = [s for s in f if s in H]
        if not hs: continue
        ext = g == len(F); tr = data.SYSTEMS if ext else [s for s in data.SYSTEMS if s not in f]; sc = trees(g); net = fr if ext else MS[g]; gbf = Z.gbm_law(D, tr, sd)
        for s in hs:
            r = np.random.default_rng([sd, 4300, list(H).index(s)]); T0, T1 = [], []; tries = 0
            while len(T0) < 100:
                tries += 1; assert tries < 40000; t = H[s][r.integers(len(H[s]))]; n = len(t['ch'][0][1])
                if n < W: continue
                i = r.integers(0, n - W + 1); fill = lambda x: np.interp(np.arange(W), np.where(np.isfinite(x))[0], x[np.isfinite(x)]) if np.isfinite(x).mean() >= .9 else None
                x = [fill(np.asarray(v[i:i + W], float)) for _, v, _ in t['ch']]; fo = [fill(np.asarray(v[i:i + W], float)) for v in t['fo']]; fo = [v for v in fo if v is not None and np.ptp(v) > 0]
                if any(v is None for v in x) or not fo or (t['active'] is not None and np.asarray(t['active'])[i:i + W].mean() < .3): continue
                k = r.random(len(x)) > .15
                while k.sum() < min(3, len(x)): k[r.integers(len(x))] = True
                p = r.permutation(np.where(k)[0]); y = np.array([LI[(t['ch'][c][0], r.choice(list(CONV[t['ch'][c][0]])))] for c in p]); XX = np.array([data.sig(to_unit(l, x[c])) for c, l in zip(p, y)]); ff = [fo[c] for c in r.permutation(len(fo))[:5]]
                T0.append(build.finish(dict(X=XX.copy(), y=y, dt=t['dt']), EQ)); T1.append(build.finish(dict(X=np.concatenate([XX, np.array([data.sig(v) for v in ff])]), y=np.concatenate([y, np.full(len(ff), -1)]), dt=t['dt']), EQ))
            for tag, T in (('alone', T0), ('with foreign', T1)):
                U, un = M.score_trees(sc, {s: T}, s); P = {'PARITY': soft(dec(net, T, U, un, np.zeros_like(U))), 'Scorer': soft(U * float(torch.exp(net.la))), 'LightGBM + laws': soft(gbf({s: T}, s))}; y = yv(T)
                for m, p in P.items(): R[(s, tag, m)] = dict(y=y, p=p.argmax(1), c=p.max(1))
            q = R[(s, 'with foreign', 'PARITY')]; o = R[(s, 'alone', 'PARITY')]; v = q['y'] >= 0; print(s, 'alone', round((o['p'] == o['y']).mean(), 3), 'with foreign', round((q['p'] == q['y'])[v].mean(), 3), 'foreign conf>=.9', round((q['c'][~v] >= .9).mean(), 3), 'vocab conf>=.9', round((q['c'][v] >= .9).mean(), 3), round(time.time() - t0), flush=True); save(R)
print('done', round(time.time() - t0))
