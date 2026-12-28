"""Design choices on the nine design systems: limit of the weight, inequality laws, dependence factor. usage: dev2.py SEED"""
import sys, time, numpy as np, pickle, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, model as M
sd = int(sys.argv[1]); D = build.bank(sd); D = {s: D[s] for s in data.DEV}; F = cv.DEVF; seen = cv.seen_map(D, F); t0 = time.time()
def show(n, out):
    a = cv.acc(D, out, seen); g = lambda k: np.nanmean([v[k] for v in a.values()]); print(f"{sd} {n:26s} joint {g('joint'):.3f} qty {g('qty'):.3f} seen {g('seen'):.3f} unseen {g('unseen'):.3f} | " + ' '.join(f"{s[:5]}:{v['joint']:.2f}" for s, v in a.items()), round(time.time() - t0), flush=True)
import os; pk = build.CACHE + f'dev_et_{sd}.pkl'
if os.path.exists(pk): fi, inn = pickle.load(open(pk, 'rb'))
else: fi, inn = cv.scorer_cv(D, F, sd, log=True); pickle.dump((fi, inn), open(pk, 'wb')); show('scorer', {s: fi[g][s][0] for g, f in enumerate(F) for s in f})
V = {f'cap{c}': dict(edge=False, cap=c, gkw=dict(kinds=(0,))) for c in (12, 20, 30)}; V['cap20 ineq'] = dict(edge=False, cap=20, gkw=dict(kinds=(0, 1))); V['cap20 nogate'] = dict(edge=False, cap=20, gate=False, gkw=dict(kinds=(0,)))
for n in (sys.argv[2].split(',') if len(sys.argv) > 2 else V): o, _ = cv.decoder_cv(D, F, fi, inn, sd, **V[n]); show(n, o)
