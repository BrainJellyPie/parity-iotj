"""Write every plotted value of Figs. 2 to 8 to figures/fig_data.json. Every value comes from the files in out/. usage: make_fig_data.py"""
import glob, json, os, pickle, numpy as np
from units import *; import data, laws, theory
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, 'out', ''); L = lambda n: pickle.load(open(O + n + '.pkl', 'rb')); J = lambda n: json.load(open(O + n + '.json')); D = {}
S, V, W, B, C, R4 = J('summary'), J('v4'), J('v4b'), J('v5b'), J('v5c'), J('r4_summary'); GP, PS = V['groups'], V['per system']; ac = lambda g, m: V[g]['PARITY'] if m == 'PARITY' else V[g][m]['acc']; HO = 'held-out with laws'; PW = 'Pairs + learned weights'
r_ = lambda a, k=4: [float(f'{x:.{k}g}') for x in np.asarray(a, float).ravel()]; m_ = lambda a, k=4: [r_(x, k) for x in np.asarray(a, float)]
# Fig. 2
A, Z = L('audit'), L('residuals'); gx = np.linspace(-4, 0, 220)
def dens(v): v = np.log10(np.maximum(v, 1.2e-4)); h = np.exp(-.5 * ((gx[:, None] - v[None]) / .11)**2).mean(1); return h / h.max()
D['fig2'] = dict(rows=[[laws.FAMILY[r['law']], float(r['scale'])] for r in A['rows']], ridges=[[n, laws.FAMILY[n], r_(dens(Z['true'][n])), r_(dens(Z['false'][n]))] for n in ('PF|P,Q', 'P=tau.om', 'e|es,RH', 'S=VI', 'Td|T,RH', 'P=C.flow.dT', 'PQ=VI', 'P=VI', 'w|T,RH')])
D['new2'] = [[t, {m: ac(f'misfit HO {k}', m)[0] for m in ('PARITY', PW, 'Law matching', 'Scorer')}, V[f'misfit HO {k}']['n']] for t, k in (('< 0.5', '<0.5'), ('0.5–2', '0.5-2'), ('> 2', '>2'))]
# Fig. 3
VAR = ('n', 'PARITY', 'Scorer', 'One round', 'Votes', 'LightGBM + learned weights', 'ExtraTrees + learned weights', 'Pairs + fit'); CMP = [m for m in V[HO] if m not in VAR]; best = max(CMP, key=lambda m: ac(HO, m)[0])
DM = {**{s: 'air' for s in GP['AIR'] + ['Loess Plateau', 'Irish Home']}, **{s: 'power' for s in GP['POW']}, **{s: 'machine' for s in GP['HEAT'] + ['Solar House', 'Gas Turbine']}}
D['new3a'] = {m: [ac(HO + ', covered', m), ac(HO + ', other', m)] for m in ['PARITY', 'Scorer'] + CMP if m in V[HO + ', covered']}
D['new3'] = dict(best=best, pairs=[[PS[s][best], PS[s]['PARITY'], DM.get(s) or data.DOMAIN[s], s in GP['LAW']] for s in GP['ALL']], bins={m: [ac(f'laws HO {k}', m)[0] for k in ('0', '1', '2-3', '4+')] for m in ('PARITY', 'Scorer')}, library=W['library'], wrong=W['wrong']['wrong'][0])
# Fig. 4
E = L('example'); y, X, Bf, ck, w, ek = E['y'], E['X'], E['B'], E['ck'], E['w'], E['ek']; wt = [float(w[ek == k].mean()) for k in range(len(ck))]
D['fig4'] = dict(lab=[list(l) for l in LAB], y=[int(i) for i in y], X=m_(X, 5), before=m_(Bf[0], 6), after=m_(Bf[-1], 6), checks=[dict(law=laws.LN[c[0]], m=[[int(i), int(l)] for i, l in c[1]], d=float(c[2]), s=float(c[3]), w=wt[j], true=bool(all(y[i] == l for i, l in c[1]))) for j, c in enumerate(ck)], v0=float(np.median([to_base(y[i], X[i]) for i in range(len(y)) if LAB[y[i]][0] == 'V'])))
# Fig. 5
D['new5'] = {}; D['new5a'] = {m: ac(HO, m) for m in ('PARITY', 'Votes', PW, 'LightGBM + learned weights', 'LightGBM + laws', 'Scorer')}; D['fig8'] = dict(heldout={f: {k: v[:3] for k, v in r.items()} for f, r in S['heldout'].items()})
D['new5c'] = {m: [W[f"support ('unit', {p})"][m] for p in (.1, .3, .5)] for m in ('PARITY', 'Votes')}; D['calib5'] = {m: C[m]['cal'] for m in ('PARITY', PW, 'LightGBM + laws')}
# Fig. 6
LW = ['S=VI', 'P=S.PF', 'S|P,Q', 'PF|P,Q', 'P=VI.PF', 'PQ=VI']; base = {'V': 'V', 'I': 'A', 'S': 'VA', 'P': 'W', 'Q': 'var', 'PF': 'frac'}; ER = [{'V': 'kV'}, {'I': 'mA'}, {'S': 'kVA'}, {'P': 'kW'}, {'Q': 'kvar'}, {'PF': '%'}, {'V': 'kV', 'I': 'mA'}, {'P': 'kW', 'Q': 'kvar', 'S': 'kVA', 'V': 'kV'}]; rng = np.random.default_rng(0); sh = np.zeros((8, 6))
for r, e in enumerate(ER):
    for c, l in enumerate(LW): v = theory.generic(l, rng); b = [float(to_base(LI[(q, e.get(q, base[q]))], to_unit(LI[(q, base[q])], x))) for q, x in zip(theory.R[l][2].split(), v)]; sh[r, c] = (theory.R[l][1](b) - theory.R[l][1](list(v))) / np.log(10)
D['fig6'] = dict(shift=m_(sh, 6)); D['single5'] = B['single']; D['single n5'] = B['single n']; P = (.01, .02, .05, .1, .2, .3); R = {'x': {}}
for k in ('unit', 'label'): q = lambda m, p: 100 * (1 - B[f'share {k} {p}'][m][0]); pi = lambda p: '0.99' if p < .05 else '0.9'; R['x'][k] = [q('claimed', p) for p in P]; R[k] = {'PARITY': [q('PARITY ' + pi(p), p) for p in P], 'Scorer': [q('Scorer ' + pi(p), p) for p in P], 'Pairwise': [q('Pairwise', p) for p in P], 'Rule': [q('Rule', p) for p in P]}
D['repair5'] = R
# Fig. 7
ST = [L(f'station_{i}') for i in range(3)]; s = ST[0]; M = np.mean([t['P'] for t in ST], 0); QS = ['T', 'Td', 'RH', 'p', 'v']; b = R4['archive']['Pairs b|1|0.9']
D['fig9'] = dict(cols=s['cols'], wrong=[bool(LQ[a] != LQ[b_]) for a, b_ in zip(s['true'], s['pub'])], mass=m_([[M[i][LQ == QI[q]].sum() for q in QS] for i in range(len(s['cols']))], 6), sample={c: [None if not np.isfinite(v) else float(f'{v:.5g}') for v in s['sample'][c]] for c in s['cols']})
D['new7'] = W['belief']; D['new7c'] = {**W['archive'], 'pairs': b}
# Fig. 8
D['field5'] = {k[6:]: v for k, v in B.items() if k.startswith('field ')}
json.dump(D, open(os.path.join(H, 'figures', 'fig_data.json'), 'w'), separators=(',', ':')); print({k: round(len(json.dumps(v)) / 1e3, 1) for k, v in D.items()}, 'kB')
