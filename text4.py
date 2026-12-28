"""Range check of the published labels (added to out/v4b.json) and single numbers quoted in the text -> out/text4.json. Run after agg_v4b.py"""
import os, json, glob, pickle, numpy as np
from scipy.stats import wilcoxon; from scipy.io import netcdf_file; from units import *; import data, build, laws, external as X
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); V = json.load(open(O + 'v4.json')); W = json.load(open(O + 'v4b.json')); GP = V['groups']; PS = V['per system']; T = {}
bad = lambda c: c[1][1] != c[1][2] or c[0] == 'Campus Lab total' and c[1][3] == 'PF total' or c[0] == 'Microgrid' and c[1][3] == 'SOC'
RG = pickle.load(open(O + 'r2_range_0.pkl', 'rb')); fl, ok, conf = [], [], []
for s, v in RG.items():
    for m, x in v.items():
        if m[2] < 0 or m[3] in ('V tot', 'f tot'): continue
        c = (s, tuple(m)); (fl if np.mean([not a for a, _ in x]) > .5 else ok).append(c)
        if not bad(c) and np.median([b for _, b in x]) <= .05: conf.append(c)
new = [a for a in W['new out'] if a[2] > .5]; W['range'] = dict(flag=len(fl) + len(new), right=sum(map(bad, fl))); T['confirm'] = len(conf); print('range check', len(fl), 'flagged,', sum(map(bad, fl)), 'faulty; added systems', new, '| labels in the file', len(fl) + len(ok), '| confirmed by a law', len(conf), 'of', sum(not bad(c) for c in fl + ok))
g = lambda m, G: np.array([PS[s].get(m, np.nan) for s in G]); has = np.isfinite(g('One round', GP['ND'])).all()
if has:
    T['p one round votes ND'] = float(wilcoxon(g('One round', GP['ND']), g('Votes', GP['ND'])).pvalue); T['heat one'] = V['not development heat, covered']['One round']['acc'][0]; r = [s for s in GP['ND'] if s not in GP['HEAT']]; print('one round and six, without heat flow:', len(r), 100 * g('One round', r).mean(), 100 * g('PARITY', r).mean(), 'covered air, power', [(f, 100 * V[f'not development {f}, covered']['One round']['acc'][0], 100 * V[f'not development {f}, covered']['PARITY'][0], V[f'not development {f}, covered']['One round']['p']) for f in ('air', 'power', 'heat')], 'heat all', V['not development heat']['One round'], V['not development heat']['PARITY'], 'p one vs votes', T['p one round votes ND'], 'p one vs six ND', V['not development with laws']['One round'])
# misfit of the instances in Campus Lab against other electric systems
mf = {}
for s in ('Campus Lab', 'Household', 'Steel Plant', 'PV Plant', 'Transformer', 'Port', 'Microgrid', 'Office Plug'): mf[s] = float(np.median([abs(k['d']) + k['s'] for d in build.bank(0)[s] for k in d['ck'] if laws.KIND[k['law']] == 0 and all(d['y'][i] == l for i, l in k['m'])]))
print('median misfit of correct matches', {k: round(v, 4) for k, v in mf.items()}, 'Campus Lab', {m: round(100 * v, 1) for m, v in PS['Campus Lab'].items()})
q = []
for f in sorted(glob.glob(data.DATA + 'inmet/*.nc')):
    h = netcdf_file(f, mmap=False); K = list(X.HEAD); x = np.array([h.variables[k][:].astype(float) for k in K]); x[x < -900] = np.nan; a = x[:, np.isfinite(x).all(0)]; t, td, tx, tn, dx, dn, hx, hn, rh, p, gu, v = a
    q.append([a.shape[1], ((tn <= t) & (t <= tx) & (dn <= td) & (td <= dx) & (hn <= rh) & (rh <= hx)).mean(), (gu >= v).mean(), (a[6] > a[0]).mean(), ((a[2] <= a[0]) & (a[0] <= a[1]) & (a[5] <= a[3]) & (a[3] <= a[4]) & (a[8] <= a[6]) & (a[6] <= a[7])).mean()])
q = np.array(q); print('25 files: hours', q[:, 0].min(), q[:, 0].max(), 'inferred order', q[:, 1].min(), 'gust', q[:, 2].min(), 'dew above T', q[:, 3].min(), q[:, 3].max(), 'names as given', q[:, 4].max())
json.dump(W, open(O + 'v4b.json', 'w')); json.dump(T, open(O + 'text4.json', 'w')); print(T)
