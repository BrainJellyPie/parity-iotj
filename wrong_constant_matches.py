"""Number of correct matches that remain with wrong constants, in 30 windows of each held-out system with laws and three random seeds. usage: wrong_constant_matches.py"""
import os, json, pickle, collections, numpy as np
from units import *; import build, laws, external as X
from multiprocessing import Pool
EQ = X.EQ
def count(a):
    sd, s, W, off = a; L0 = list(laws.LAWS); right = wrong = 0; by = collections.Counter(); ok = lambda d, ck: [c for c in ck if laws.KIND[c['law']] == 0 and all(d['y'][i] == l for i, l in c['m'])]
    laws.LAWS[:] = [(*l[:4], [c + o for c in l[4]], l[5]) for l, o in zip(L0, off)]
    for d in W: a0, a1 = ok(d, d['ck']), ok(d, laws.compile_checks(np.asarray(d['X'], float), d['dt'], laws=EQ)); right += len(a0); wrong += len(a1); by.update(laws.LN[c['law']] for c in a1)
    laws.LAWS[:] = L0; return sd, right, wrong, by
if __name__ == '__main__':
    HO = json.load(open(X.OUT + 'v4.json'))['groups']['HO']; J = []
    for sd in (0, 1, 2):
        B = {}; [B.update(pickle.load(open(build.CACHE + f'{k}_{sd}.pkl', 'rb'))) for k in ('external', 'external2')]
        r = np.random.default_rng(sd + 50); off = r.choice([-1, 1], len(laws.LAWS)) * np.log(r.uniform(1.4, 2.8, len(laws.LAWS))); J += [(sd, s, B[s][:30], off) for s in HO]
    with Pool(2) as P: R = P.map(count, J, chunksize=2)
    for sd in (0, 1, 2): q = [r for r in R if r[0] == sd]; b = collections.Counter(); [b.update(r[3]) for r in q]; print('seed', sd, 'correct matches with right constants', sum(r[1] for r in q), 'with wrong constants', sum(r[2] for r in q), dict(b))
