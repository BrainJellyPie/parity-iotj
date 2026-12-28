"""Support among the channels, fewer laws, wrong constants, and check of the published labels over the 54 systems -> out/v4b.json"""
import os, json, glob, pickle, collections, numpy as np
from scipy.stats import wilcoxon; from units import *; import data
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); L = lambda n: {int(f[-5]): pickle.load(open(f, 'rb')) for f in sorted(glob.glob(O + n + '_[0-9].pkl'))}; V = json.load(open(O + 'v4.json')); GP = V['groups']; HO, X1, X2, LW = GP['HO'], GP['X1'], GP['X2'], GP['LW']; out = {}
H1 = [s for s in HO if s in X1]; LAWCV = [s for s in GP['LAW'] if s in data.SYSTEMS]
def boot(x, n=10000): x = np.asarray(x, float); x = x[np.isfinite(x)]; r = np.random.default_rng(0); b = x[r.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
AD = L('r2_added')
# ---- support among the channels of a match under wrong recorded labels, cross-validated systems with laws, covered channels
SU = L('r1_support')
for kd in sorted({k[:2] for k in SU[min(SU)]}, key=str):
    a = {m: np.array([np.nanmean([r[(*kd, m, s)][1] for r in SU.values()]) for s in LAWCV]) for m in ('PARITY', 'One round', 'Votes')}; out[f'support {kd}'] = {**{m: float(v.mean()) for m, v in a.items()}, 'p': float(wilcoxon(a['PARITY'], a['Votes']).pvalue), 'p1': float(wilcoxon(a['One round'], a['Votes']).pvalue), 'n': len(LAWCV)}; print('support', kd, out[f'support {kd}'])
# ---- fewer laws, wrong constants
LB, PL, PO = L('further_library'), L('r2_placebo'), L('further_placebo'); lib = {}
for src, sy in ((LB, H1), ({k: v['library'] for k, v in AD.items() if v.get('library')}, X2)):
    for r in src.values():
        for (k, rep, s), v in r.items():
            if s in sy: lib.setdefault(k, {}).setdefault(s, []).append(v)
print('library systems', {k: len(v) for k, v in lib.items()}); out['library'] = [[k, *boot([np.mean(v[s]) for s in HO if s in v])] for k, v in sorted(lib.items())]; print(out['library'])
wr = {s: [r[s] for r in (PO if s in H1 else PL).values() if s in r] for s in HO}; wr = {s: {k: np.mean([x[k] for x in v]) for k in ('scorer', 'wrong', 'right')} for s, v in wr.items() if v}
if wr: a = {k: np.array([v[k] for v in wr.values()]) for k in ('scorer', 'wrong', 'right')}; out['wrong'] = {**{k: boot(v) for k, v in a.items()}, 'n': len(wr), 'p right': float(wilcoxon(a['wrong'], a['right']).pvalue), 'p scorer': float(wilcoxon(a['wrong'], a['scorer']).pvalue)}; print('wrong constants', out['wrong'])
# ---- check of published labels
A1, A2, RG = L('r1_audit'), L('r2_audit2'), pickle.load(open(O + 'r2_range_0.pkl', 'rb')); K = {}
bad = lambda c: c[1][1] != c[1][2] or c[0] == 'Campus Lab total' and c[1][3] == 'PF total' or c[0] == 'Microgrid' and c[1][3] == 'SOC'
for r in A1.values():
    for s, v in r.items():
        for i, m in enumerate(v['meta']):
            if m[2] < 0 or m[3] in ('V tot', 'f tot'): continue
            e = K.setdefault((s, tuple(m)), collections.defaultdict(list)); [e[k].append(v['P'][k][i]) for k in v['P']]; e['rule'].append(int(v['rule'][i]))
NEWK = {}
for r in A2.values():
    for s, v in r.items():
        for m, x in v.items(): e = NEWK.setdefault((s, (0, m[3], m[3], f'{m[1]} {m[2]}')), collections.defaultdict(list)); [e[k].append(q) for k, q in x['P'].items()]; e['rule'].append(x['rule']); e['out'].append(x['out'])
print('labels', len(K), '+', len(NEWK), {s: sum(k[0] == s for k in NEWK) for s in X2}); print('range file', type(next(iter(RG.values()))), str(list(RG['Macapa Station'].items())[:2])[:300]); rg = {}
for s, v in RG.items():
    for m, x in v.items(): rg[(s, tuple(m))] = x
T = {**K, **NEWK}; F = [c for c in T if bad(c)]; print('faulty', len(F)); out['labels'] = len(T); out['faulty'] = len(F); out['belief'] = []
for k, n in ((('PARITY', .9), 'PARITY 0.9'), (('PARITY', .99), 'PARITY 0.99'), (('Scorer', .9), 'Scorer 0.9'), ('rule', 'rule')):
    z = {c: (np.bincount(e['rule']).argmax() if k == 'rule' else np.mean(e[k], 0).argmax()) for c, e in T.items()}; f = [c for c in T if z[c] != c[1][2]]; out['audit ' + n] = dict(flag=len(f), right=sum(map(bad, f)), fixed=sum(int(z[c] == c[1][1] and z[c] != c[1][2]) for c in F)); print(n, out['audit ' + n], 'not faulty but flagged', [(c[0], c[1][3], LAB[c[1][2]], LAB[z[c]], None if k == 'rule' else round(float(np.mean(T[c][k], 0)[c[1][2]]), 2)) for c in f if not bad(c)][:14])
DM = {**{s: 'air' for s in GP['AIR']}, **{s: 'power' for s in GP['POW']}, **{s: 'machine' for s in GP['HEAT']}}
for c, e in T.items(): s = c[0].replace(' total', ''); out['belief'].append([DM.get(s) or data.DOMAIN.get(s, 'air' if s in ('Loess Plateau', 'Irish Home') else 'machine'), bool(bad(c)), float(np.mean(e[('PARITY', .9)], 0)[c[1][2]])])
print('beliefs below .5 of correct labels', [(c[0], c[1][3], round(float(np.mean(e[('PARITY', .9)], 0)[c[1][2]]), 2)) for c, e in T.items() if not bad(c) and np.mean(e[('PARITY', .9)], 0)[c[1][2]] < .5])
out['new out'] = [[c[0], c[1][3], float(np.mean(e['out']))] for c, e in NEWK.items() if np.mean(e['out']) > .1]; print('added systems outside the sensor range', out['new out'])
# ---- 25 files of the Brazilian archive
IN = L('r2_inmet'); d = collections.defaultdict(list); single = [((v['P']['PARITY'].argmax(1) == v['true']) & (v['true'] != v['pub'])).sum() for r in IN.values() for v in r.values()]; print('corrected columns in single runs', collections.Counter(map(int, single)), [(sd, f) for sd, r in IN.items() for f, v in r.items() if ((v['P']['PARITY'].argmax(1) == v['true']) & (v['true'] != v['pub'])).sum() < 7])
for f in IN[0]:
    q = [r[f] for r in IN.values()]; t, p = q[0]['true'], q[0]['pub']; b = t != p                                             # beliefs averaged over the windows of all seeds, as for the other systems
    for k in ('PARITY', 'Scorer'): g = np.mean([v['P'][k] for v in q], 0).argmax(1); d[k].append((((g != p) & b).sum(), ((g == t) & b).sum(), ((g != p) & ~b).sum()))
    o = np.mean([v['out'] for v in q], 0) > .5; d['range'].append(((o & b).sum(), 0, (o & ~b).sum())); g = np.array([np.bincount([v['rule'][a] for v in q]).argmax() for a in range(12)]); d['rule'].append((((g != p) & b).sum(), ((g == t) & b).sum(), ((g != p) & ~b).sum()))
out['archive'] = {k: dict(found=float(np.mean([x[0] for x in v])), fixed=float(np.mean([x[1] for x in v])), false=float(np.mean([x[2] for x in v])), lo=int(min(x[0] for x in v)), hi=int(max(x[0] for x in v)), files=len(v)) for k, v in d.items()}; print('archive', {k: len(v) for k, v in IN.items()}, out['archive'])
json.dump(out, open(O + 'v4b.json', 'w')); print('saved')
