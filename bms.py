"""Points of the building management system: quantity in the vocabulary, covered by a law"""
import pandas as pd, numpy as np, re, json, collections, warnings; warnings.filterwarnings('ignore')
from units import *; import data, laws, external2 as X2, external as X, pickle, build
x = pd.read_excel(data.DATA + 'z4746415/cooling_july_october.xlsx', header=None); h = [i for i in range(80, 100) if str(x.iloc[i, 1]) == 'DateTime'][0]; P = [str(c) for c in x.iloc[h, 2:] if str(c) != 'nan']; print(len(P), 'points')
def q(n):
    if re.search(r'Enable|_Mode|OUT$|\.SP$|kVArh', n): return None
    for a, b in ((r'Global', 'G'), (r'\.Hz$', 'f'), (r'\.I_III$|\.I[RST]$', 'I'), (r'kWh', 'E'), (r'\.PF_', 'PF'), (r'\.V_III$|\.V(RS|ST|TR)$', 'V'), (r'\.VAr$', 'Q'), (r'\.VA$', 'S'), (r'\.W$', 'P'), (r'_C[56]\.PV|_CP\d+\.PV', 'flow'), (r'_AT\.PV|_ST\d\.PV|_SP\d+\.PV|_ST[ABCD]\.PV|FCM\d\.PV$', 'T')):
        if re.search(a, n): return b
    return '?'
V = {n: q(n) for n in P}; c = collections.Counter(V.values()); print(c, 'in the vocabulary', sum(v for k, v in c.items() if k)); assert '?' not in c
S = X2.load()['Laboratory Building']; r = np.random.default_rng(0)
for k, t in enumerate(S):
    o = collections.Counter(); n = 0; cov = collections.Counter()
    for _ in range(12):
        try: d = data.draw([t], r, drop=0)
        except RuntimeError: break
        n += 1; hit = set()
        for m in laws.compile_checks(d['X'], d['dt'], laws=X.EQ):
            if all(d['y'][i] == l for i, l in m['m']): o[laws.LN[m['law']]] += 1; hit |= {i for i, _ in m['m']}
        for i in hit: cov[LAB[d['y'][i]][0] + str(d['g'][i])] += 1
    print('unit', k, 'channels', len(t['ch']), dict(o), n, {a: round(b / max(n, 1), 2) for a, b in cov.items()})
