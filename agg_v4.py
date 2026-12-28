"""Results of all groups of systems over the 54 systems -> out/v4.json"""
import sys, os, json, glob, pickle, collections, numpy as np
from scipy.stats import wilcoxon; from units import *; import build, laws, data
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); L = lambda n: pickle.load(open(O + n + '.pkl', 'rb')); R = {}; out = {}; EX = lambda n: os.path.exists(O + n + '.pkl')
X1 = ['Macapa Station', 'Loess Plateau', 'Rome Network', 'Namib Coast', 'Beech Forest', 'Gas Turbine', 'Jaw Crusher', 'Solar House', 'Irish Home', 'Ventilation Meter']; SY = data.SYSTEMS; DEV = data.DEV; CVO = [s for s in SY if s not in DEV]
def add(src, only=None):
    for m, r in src.items():
        if only is None or m in only:
            for s, v in r.items(): R.setdefault(m, {}).setdefault(s, {})[sd] = v
for sd in (0, 1, 2):
    for n in ('baselines', 'parity', 'external', 'external2'):
        if EX(f'{n}_{sd}'): add(L(f'{n}_{sd}'))
    if EX(f'r1_mech_{sd}'): add(L(f'r1_mech_{sd}'), ('One round', 'Votes', 'LightGBM + learned weights', 'ExtraTrees + learned weights'))
    if EX(f'r2_pairs_{sd}'): add(L(f'r2_pairs_{sd}'))
    if EX(f'r2_added_{sd}'): add(L(f'r2_added_{sd}'), ('One round', 'Votes', 'LightGBM + learned weights', 'ExtraTrees + learned weights', 'Pairs + fit', 'Pairs + learned weights'))
X2 = [s for s in R['PARITY'] if s not in SY + X1]; ALL = SY + X1 + X2; BK = {}
for sd in (0, 1, 2):
    BK[sd] = {**build.bank(sd)}
    for n in ('external', 'external2'):
        p = build.CACHE + f'{n}_{sd}.pkl'
        if os.path.exists(p): BK[sd].update(pickle.load(open(p, 'rb')))
CV, NLW, MF = {}, {}, {}
for sd in BK:
    for s, w in BK[sd].items():
        n, mf = [], []
        for d in w:
            a = np.zeros(len(d['y']), int); b = np.full(len(d['y']), np.inf)
            for k in d['ck']:
                if laws.KIND[k['law']] == 0 and all(d['y'][i] == l for i, l in k['m']):
                    for i, _ in k['m']: a[i] += 1; b[i] = min(b[i], abs(k['d']) + k['s'])
            n.append(a); mf.append(b)
        NLW[(s, sd)] = np.concatenate(n); CV[(s, sd)] = NLW[(s, sd)] > 0; MF[(s, sd)] = np.concatenate(mf)
LW = data.NOLAW + ['Beijing', 'Loess Plateau', 'Gas Turbine', 'Solar House', 'Irish Home']; LAW = [s for s in ALL if s not in LW]
AIR = ['Jena', 'Appliances', 'Occupancy', 'Air Quality', 'Seoul Bike', 'Steppe Station', 'Flux Tower', 'Evaporative AHU', 'Macapa Station', 'Rome Network', 'Namib Coast', 'Beech Forest', 'Shabakty Lake', 'Rewetted Peatland', 'Encanto Golf Course', 'South Greenland', 'Korean Cities', 'Iyerpadi Station', 'Loobos Forest', 'Mato Grosso Fluxes', 'Drained Peatlands', 'Saline Farmland']
POW = ['Household', 'Steel Plant', 'PV Plant', 'Campus Lab', 'Transformer', 'Port', 'Microgrid', 'Office Plug', 'Jaw Crusher', 'Ventilation Meter', 'Rooftop PV', 'Car Charger', 'Charging Laboratory', 'Household Meter']; HEAT = ['Solar Heat', 'Trough Plant', 'Hydraulic Rig', 'Hybrid Car', 'Compressor Heat Recovery', 'Laboratory Building']; assert sorted(AIR + POW + HEAT) == sorted(LAW), set(AIR + POW + HEAT) ^ set(LAW)
HO = [s for s in X1 + X2 if s in LAW]; CO = [s for s in CVO if s in LAW]; ND = CO + HO; NDA = CVO + X1 + X2; I = lambda a, b: [s for s in a if s in b]
MS = ['LightGBM + laws', 'ExtraTrees + laws', 'Pairs + learned weights', 'Law matching', 'Co-occurrence CRF', 'SetTransformer', 'LightGBM', 'ExtraTrees', 'RandomForest', 'TabM', 'InceptionTime', 'Mantis', 'Scorer']; VAR = ['One round', 'Votes', 'LightGBM + learned weights', 'ExtraTrees + learned weights', 'Pairs + fit']
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 0
    for r, i in enumerate(o): m = max(m, min(1, (len(p) - r) * p[i])); q[i] = m
    return q
def per(m, G, on=None, f=lambda v: v['p'] == v['y']):
    o = []
    for s in G:
        a = [f(v)[np.ones(len(v['y']), bool) if on is None else on(s, sd)].mean() for sd, v in R.get(m, {}).get(s, {}).items() if on is None or on(s, sd).sum() >= 5]; o.append(np.mean(a) if a else np.nan)
    return np.array(o)
def boot(x, n=10000): x = np.asarray(x, float); x = x[np.isfinite(x)]; r = np.random.default_rng(0); b = x[r.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
ON = lambda s, sd: CV[(s, sd)]; OFF = lambda s, sd: ~CV[(s, sd)]
def group(t, G, on=None, f=lambda v: v['p'] == v['y'], show=True):
    r = per('PARITY', G, on, f); k = np.isfinite(r); d = {'n': int(k.sum()), 'PARITY': boot(r[k])}; p = []; ms = [m for m in MS + VAR if np.isfinite(per(m, G, on, f)[k]).all()]
    for m in ms: a = per(m, G, on, f)[k]; q = float(wilcoxon(r[k], a).pvalue) if np.any(r[k] != a) and len(a) > 1 else 1.; d[m] = dict(acc=boot(a), p=q, w=int((r[k] > a).sum()), l=int((r[k] < a).sum()))
    mm = [m for m in MS if m in ms]; h = holm(np.array([d[m]['p'] for m in mm])); [d[m].__setitem__('holm', float(x)) for m, x in zip(mm, h)]; out[t] = d
    if show: print(f"{t:44s} n={d['n']:2d} PARITY {100 * d['PARITY'][0]:.1f} [{100 * d['PARITY'][1]:.1f}, {100 * d['PARITY'][2]:.1f}] |", ' | '.join(f"{m} {100 * d[m]['acc'][0]:.1f} {d[m]['w']}/{d[m]['l']} p={d[m]['p']:.4f} h={d[m].get('holm', np.nan):.4f}" for m in ms), flush=True)
for t, G in (('held-out with laws', HO), ('held-out added', X2), ('held-out first', I(X1, LAW)), ('cross-validated with laws', CO), ('not development with laws', ND), ('not development all', NDA), ('all', ALL), ('all with laws', LAW), ('without laws', LW), ('development', DEV)):
    group(t, G)
    if t in ('held-out with laws', 'not development with laws', 'held-out added', 'all with laws', 'cross-validated with laws'): group(t + ', covered', G, ON); group(t + ', other', G, OFF)
for t, F_ in (('air', AIR), ('power', POW), ('heat', HEAT)): group(f'held-out {t}', I(HO, F_)); group(f'not development {t}', I(ND, F_)); group(f'not development {t}, covered', I(ND, F_), ON)
qn = lambda v: LQ[v['p']] == LQ[v['y']]; group('held-out with laws, quantity', HO, None, qn); group('not development with laws, quantity', ND, None, qn)
for t, G in (('HO', HO), ('ND', ND)):
    for lo, hi, n in ((0, 0, '0'), (1, 1, '1'), (2, 3, '2-3'), (4, 99, '4+')): group(f'laws {t} {n}', G, lambda s, sd: (NLW[(s, sd)] >= lo) & (NLW[(s, sd)] <= hi), show=False); d = out[f'laws {t} {n}']; print('laws', t, n, d['n'], {m: round(100 * (d[m]['acc'] if m != 'PARITY' else d[m])[0], 1) for m in ('PARITY', 'Scorer', 'LightGBM + laws', 'Law matching')})
    for lo, hi, n in ((0, .005, '<0.5'), (.005, .02, '0.5-2'), (.02, 9, '>2')): group(f'misfit {t} {n}', G, lambda s, sd: (MF[(s, sd)] >= lo) & (MF[(s, sd)] < hi), show=False); d = out[f'misfit {t} {n}']; print('misfit', t, n, d['n'], {m: round(100 * (d[m]['acc'] if m != 'PARITY' else d[m])[0], 1) for m in ('PARITY', 'Scorer', 'LightGBM + laws', 'Law matching')})
    for m in ('PARITY', 'LightGBM + laws', 'ExtraTrees + laws', 'Scorer'):
        o = []
        for th in (.5, .8, .9, .95): a = [np.concatenate([v['c'] >= th for v in R[m][s].values()]) for s in G]; b = [np.concatenate([(v['p'] == v['y'])[v['c'] >= th] for v in R[m][s].values()]) for s in G]; o.append((th, 100 * float(np.mean([x.mean() for x in a])), 100 * float(np.mean([x.mean() for x in b if len(x) >= 20]))))
        out[f'conf {t} {m}'] = o; print('confidence', t, m, [(a, round(b, 1), round(c, 1)) for a, b, c in o])
        c = np.concatenate([v['c'] for s in G for v in R[m][s].values()]); h = np.concatenate([v['p'] == v['y'] for s in G for v in R[m][s].values()]); q = np.clip((c * 10).astype(int), 0, 9); out[f'calibration {t} {m}'] = [[float(c[q == k].mean()), float(h[q == k].mean()), float((q == k).mean())] for k in range(10) if (q == k).sum() > 50]
def nsat(d, lab, v): return sum(laws.KIND[k['law']] == 0 and all(lab[i] == l for i, l in k['m']) and any(i == v for i, _ in k['m']) for k in d['ck'])
for t, G in (('HO', HO), ('ND', ND)):
    PS = []; conf = collections.Counter()
    for s in G:
        c = collections.Counter()
        for sd in BK:
            if sd not in R['PARITY'].get(s, {}): continue
            v = R['PARITY'][s][sd]; i = 0
            for d in BK[sd][s]:
                n = len(d['y']); p = v['p'][i:i + n]; k = CV[(s, sd)][i:i + n]; i += n; c['channels'] += int(k.sum())
                for a in np.where(k & (p != d['y']))[0]: x, y = nsat(d, p, a), nsat(d, d['y'], a); c['tie' if x >= y else 'fewer' if x else 'none'] += 1; conf[(LAB[d['y'][a]][0], LAB[p[a]][0] if LQ[p[a]] != LQ[d['y'][a]] else 'unit')] += 1
        PS.append({k: v / c['channels'] for k, v in c.items()})
    out[f'errors {t}'] = {k: float(np.mean([q.get(k, 0) for q in PS])) for k in ('tie', 'fewer', 'none')}; print('errors on covered channels', t, out[f'errors {t}'], conf.most_common(14))
out['per system'] = {s: {m: float(per(m, [s])[0]) for m in ['PARITY'] + MS + VAR} for s in ALL}; out['covered share'] = {s: float(np.mean([CV[(s, sd)].mean() for sd in BK if (s, sd) in CV])) for s in ALL}; out['groups'] = dict(HO=HO, CO=CO, ND=ND, NDA=NDA, ALL=ALL, LAW=LAW, LW=LW, DEV=DEV, X1=X1, X2=X2, AIR=AIR, POW=POW, HEAT=HEAT)
print('covered share', {t: round(100 * float(np.mean([out['covered share'][s] for s in G])), 1) for t, G in (('HO', HO), ('ND', ND), ('LAW', LAW))}); json.dump(out, open(O + 'v4.json', 'w'))
