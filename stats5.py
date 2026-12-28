"""Leads of PARITY, sets of held-out systems, and channels by misfit -> out/v5.json"""
import os, json, pickle, numpy as np
from scipy.stats import wilcoxon; from units import *; import build, laws
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); V = json.load(open(O + 'v4.json')); GP, PS = V['groups'], V['per system']; HO, X1, X2 = GP['HO'], GP['X1'], GP['X2']; out = {}
def boot(x, n=10000): x = np.asarray(x, float); r = np.random.default_rng(0); b = x[r.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975)), float(np.median(x))]
v = lambda m, G: np.array([PS[s][m] for s in G]); A26 = X1 + X2; AIR, POW, HEAT = [[s for s in HO if s in GP[k]] for k in ('AIR', 'POW', 'HEAT')]
MS = [m for m in PS[HO[0]] if m != 'PARITY']
for t, G in (('HO', HO), ('all 26', A26), ('first set', X1), ('second set', X2), ('first set with laws', [s for s in X1 if s in HO]), ('air', AIR), ('power', POW), ('heat', HEAT), ('NDA', GP['NDA']), ('ND', GP['ND'])):
    out['acc ' + t] = {m: boot(v(m, G))[:3] for m in ['PARITY'] + MS}; out['lead ' + t] = {m: boot(v('PARITY', G) - v(m, G)) for m in MS}; out['p ' + t] = {m: float(wilcoxon(v('PARITY', G), v(m, G)).pvalue) if len(G) > 5 else None for m in MS}
    c = 'Pairs + learned weights'; d = v('PARITY', G) - v(c, G); print(t, len(G), 'PARITY', round(100 * v('PARITY', G).mean(), 1), 'pairwise', round(100 * v(c, G).mean(), 1), 'lead', [round(100 * x, 1) for x in out['lead ' + t][c]], 'won/lost', int((d > 0).sum()), int((d < 0).sum()), 'p', out['p ' + t][c], '| best without laws', max((round(100 * v(m, G).mean(), 1), m) for m in ('Co-occurrence CRF', 'SetTransformer', 'LightGBM', 'ExtraTrees', 'RandomForest', 'TabM', 'InceptionTime', 'Mantis')))
n, nc, bins, sysb = 0, 0, np.zeros(3), [set(), set(), set()]; cov = {}; lawc = {}
for sd in (0, 1, 2):
    BK = {}; [BK.update(pickle.load(open(build.CACHE + f'{k}_{sd}.pkl', 'rb'))) for k in ('external', 'external2')]
    for s in HO:
        for d in BK[s]:
            b = np.full(len(d['y']), np.inf)
            for k in d['ck']:
                if laws.KIND[k['law']] == 0 and all(d['y'][i] == l for i, l in k['m']):
                    for i, _ in k['m']: b[i] = min(b[i], abs(k['d']) + k['s'])
            n += len(b); q = np.isfinite(b); nc += q.sum(); cov.setdefault(s, []).append(q.mean())
            for j, (lo, hi) in enumerate(((0, .005), (.005, .02), (.02, 9))):
                z = (b >= lo) & (b < hi); bins[j] += z.sum(); z.any() and sysb[j].add(s)
out['bins'] = dict(channels=bins.tolist(), systems=[len(x) for x in sysb], labels=int(n), covered=int(nc), share=float(np.mean([np.mean(x) for x in cov.values()])), cov={s: float(np.mean(x)) for s, x in cov.items()}); print(out['bins'])
print('misfit bins', {k: {m: round(100 * (V[f'misfit HO {k}'][m]['acc'] if m != 'PARITY' else V[f'misfit HO {k}'][m])[0], 1) for m in ('PARITY', 'Pairs + learned weights', 'Law matching', 'LightGBM + laws', 'Scorer')} for k in ('<0.5', '0.5-2', '>2')}, [V[f'misfit HO {k}']['n'] for k in ('<0.5', '0.5-2', '>2')])
json.dump(out, open(O + 'v5.json', 'w'))
