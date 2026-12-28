"""Check of the published labels by the classifiers with laws, beliefs averaged over the windows of all seeds -> out/r4_summary.json"""
import pickle, json, collections, numpy as np, os
from units import *
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); R = [pickle.load(open(O + f'r4_published_{s}.pkl', 'rb')) for s in range(3) if os.path.exists(O + f'r4_published_{s}.pkl')]
T = collections.defaultdict(list)
for r in R:
    for (k, s), v in r.items():
        if k == 'archive': continue
        for m, p in v.items():
            if k == 'first' and (m[2] < 0 or m[3] in ('V tot', 'f tot')): continue
            T[(s, tuple(m) if k == 'first' else (0, m[3], m[3], f'{m[1]} {m[2]}'))].append(p)
bad = lambda c: c[1][1] != c[1][2] or c[0] == 'Campus Lab total' and c[1][3] == 'PF total' or c[0] == 'Microgrid' and c[1][3] == 'SOC'
F = [c for c in T if bad(c)]; print('labels', len(T), 'faulty', len(F), 'seeds', len(R)); out = dict(labels=len(T), faulty=len(F), single={}, archive={})
AR = sorted({s for k, s in R[0] if k == 'archive'}); keys = list(next(iter(T.values()))[0])
for key in keys:
    z = {c: np.mean([p[key] for p in v], 0) for c, v in T.items()}; f = [c for c in T if z[c].argmax() != c[1][2]]; g = [c for c in f if bad(c)]
    a = []
    for s in AR:
        q = [r[('archive', s)] for r in R if ('archive', s) in r]; t, p = q[0]['true'], q[0]['pub']; b = t != p; m = np.mean([v['P'][key] for v in q], 0).argmax(1); a.append((((m != p) & b).sum(), ((m == t) & b).sum(), ((m != p) & ~b).sum()))
    a = np.array(a) if a else np.zeros((1, 3)); n = '|'.join(map(str, key)); out['single'][n] = dict(rejected=len(g), corrected=sum(int(z[c].argmax() == c[1][1]) for c in F if c[1][1] != c[1][2]), others=len(f) - len(g)); out['archive'][n] = dict(found=float(a[:, 0].mean()), fixed=float(a[:, 1].mean()), false=float(a[:, 2].mean()), lo=int(a[:, 0].min()), hi=int(a[:, 0].max()))
    if key[2] == .9 and key[1] == 1: print(key, out['single'][n], out['archive'][n], 'faulty labels kept', [(c[0], c[1][3], round(float(z[c][c[1][2]]), 2)) for c in F if z[c].argmax() == c[1][2]], 'others rejected', [(c[0], c[1][3], LAB[z[c].argmax()], round(float(z[c][c[1][2]]), 2)) for c in f if not bad(c)][:12])
for m in ('Pairs a', 'Pairs b', 'ExtraTrees + laws'):
    for pi in ('0.9', '0.99'): print(m, pi, [(q, *out['single'][f'{m}|{q}|{pi}'].values(), *[round(x, 1) for x in list(out['archive'][f'{m}|{q}|{pi}'].values())[:3]]) for q in (.5, .75, 1, 1.5, 2, 3)])
PO = {(c[0], c[1][3]) for c in F if c[1][3].startswith('PONTO') or c[1][3] in ('SOC', 'PF total')}; same = []; arc = []; V = [[v for v in pickle.load(open(O + f'r2_inmet_{i}.pkl', 'rb')).values()] for i in range(3)]; OUTR = {k: np.mean([pickle.load(open(O + f'r2_inmet_{i}.pkl', 'rb'))[k]['out'] for i in range(3)], 0) > .5 for k in pickle.load(open(O + 'r2_inmet_0.pkl', 'rb'))}
for key in keys:
    if not key[0].startswith('Pairs'): continue
    z = {c: np.mean([p[key] for p in T[c]], 0).argmax() for c in F}; same.append({(c[0], c[1][3]) for c in F if z[c] != c[1][2]} == PO)
key = ('Pairs b', 1, .9)
for s_ in AR: q = [r[('archive', s_)] for r in R if ('archive', s_) in r]; m = np.mean([v['P'][key] for v in q], 0).argmax(1); t, p_ = q[0]['true'], q[0]['pub']; arc.append(bool((((m != p_) & (t != p_)) == (OUTR[s_] & (t != p_))).all()))
low = min(float(np.mean([p[k] for p in T[c]], 0)[c[1][2]]) for c in F if (c[0], c[1][3]) not in PO for k in keys if k[0].startswith('Pairs')); print('same five labels as the range check at each setting', all(same), len(same), '| archive, same names as the range check', sum(arc), len(arc), '| smallest probability of a kept faulty label over the settings', round(low, 3)); out['same'] = bool(all(same)) and len(same) == 24; out['archive same'] = sum(arc)
json.dump(out, open(O + 'r4_summary.json', 'w'))
