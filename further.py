"""Fewer laws, wrong constants, and fewer training systems. usage: further.py library|placebo|training SEED"""
import sys, os, time, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, theory, model as M, external as X, baselines as Z
from multiprocessing import Pool
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); EQ = X.EQ; mode, sd = sys.argv[1], int(sys.argv[2]); t0 = time.time(); F = cv.FOLDS
LAWX = ['Macapa Station', 'Rome Network', 'Namib Coast', 'Beech Forest', 'Jaw Crusher', 'Ventilation Meter']; LAWM = [s for s in data.SYSTEMS if s not in data.NOLAW + ['Beijing']]
yv = lambda D, s: np.concatenate([d['y'] for d in D[s]]); acc = lambda D, s, b: float((np.asarray(b).argmax(1) == yv(D, s)).mean())
def scores():
    """scores and networks of the main evaluation: every system is scored by a model that never saw it"""
    D = build.bank(sd); E = X.bank(sd); fi, inn = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); fs, fr = X.models(sd)
    U = {s: fi[g][s] for g, f in enumerate(F) for s in f}; NET = {s: MS[g] for g, f in enumerate(F) for s in f}
    for s in E: U[s] = M.score_trees(fs, E, s); NET[s] = fr
    return {**D, **E}, U, NET, inn
def wrong(a):
    """the same windows with laws whose constants are wrong by a factor between 1.4 and 2.8 (up or down), which no change of unit can undo"""
    s, W_, off = a; L0 = list(laws.LAWS); laws.LAWS[:] = [(*l[:4], [c + o for c in l[4]], l[5]) for l, o in zip(L0, off)]; o = []
    for d in W_: e = dict(d); e['ck'] = laws.compile_checks(np.asarray(d['X'], float), d['dt'], laws=EQ); o.append(e)
    laws.LAWS[:] = L0; return s, o
if mode == 'library':
    D, U, NET, _ = scores(); R = {}; EI = [i for i in range(laws.NLAW) if laws.KIND[i] == 0]; r = np.random.default_rng(sd)
    for k in (0, 6, 12, 17, 23):
        for rep in range(1 if k in (0, 23) else 6):
            m = set(r.choice(EI, k, replace=False).tolist())
            for s in LAWM + LAWX: R[(k, rep, s)] = acc(D, s, M.decode(NET[s], D, s, *U[s], kinds=(0,), law_mask=m))
        print(k, round(np.mean([v for (a, _, _), v in R.items() if a == k]), 3), round(time.time() - t0), flush=True)
elif mode == 'placebo':
    D, U, NET, inn = scores(); r = np.random.default_rng(sd + 50); off = r.choice([-1, 1], len(laws.LAWS)) * np.log(r.uniform(1.4, 2.8, len(laws.LAWS)))
    with Pool(2) as P: W_ = dict(P.imap_unordered(wrong, [(s, D[s], off) for s in D]))
    print('windows', round(time.time() - t0), flush=True); R = {}
    o, _ = cv.decoder_cv(W_, F, [{s: U[s] for s in f} for f in F], inn, sd, edge=False, gkw=dict(kinds=(0,)))
    tr = data.SYSTEMS; fr = M.fit_reliability(W_, tr, {s: U[s][0] for s in tr}, {s: U[s][1] for s in tr}, seed=sd, gkw=dict(kinds=(0,)), edge=False)
    for s in D: b = o[s] if s in o else M.decode(fr, W_, s, *U[s], kinds=(0,)); R[s] = dict(wrong=acc(D, s, b), right=acc(D, s, M.decode(NET[s], D, s, *U[s], kinds=(0,))), scorer=acc(D, s, U[s][0]))
    for q, t in ((LAWM + LAWX, 'with laws'), (list(D), 'all')): print(t, {k: round(np.mean([R[s][k] for s in q]), 3) for k in ('scorer', 'wrong', 'right')}, round(time.time() - t0), flush=True)
elif mode == 'training':
    D = build.bank(sd); R = {}; r = np.random.default_rng(sd + 9)
    for g, f in enumerate(F):
        pool = r.permutation([s for s in data.SYSTEMS if s not in f]).tolist()
        for n in (4, 8, 16, 24):
            tr = pool[:n]; sc = M.fit_trees(D, tr, seed=sd); K = [tr[i::3] for i in range(3)]; US, UN = {}, {}
            for h in K:
                m = M.fit_trees(D, [s for s in tr if s not in h], seed=sd)
                for s in h: US[s], UN[s] = M.score_trees(m, D, s)
            net = M.fit_reliability(D, tr, US, UN, seed=sd, gkw=dict(kinds=(0,)), edge=False); B = {'LightGBM + laws': Z.gbm_law(D, tr, sd), 'ExtraTrees + laws': Z.et_law(D, tr, sd)}
            for s in f:
                u = M.score_trees(sc, D, s); R[(n, 'PARITY', s)] = acc(D, s, M.decode(net, D, s, *u, kinds=(0,))); R[(n, 'Scorer', s)] = acc(D, s, u[0])
                for k, b in B.items(): R[(n, k, s)] = acc(D, s, b(D, s))
        print(g, round(time.time() - t0), flush=True); pickle.dump(R, open(OUT + f'further_{mode}_{sd}.pkl', 'wb'))
    for n in (4, 8, 16, 24): print(n, {k: (round(np.mean([R[(n, k, s)] for s in data.SYSTEMS]), 3), round(np.mean([R[(n, k, s)] for s in LAWM]), 3)) for k in ('PARITY', 'LightGBM + laws', 'ExtraTrees + laws', 'Scorer')}, flush=True)
pickle.dump(R, open(OUT + f'further_{mode}_{sd}.pkl', 'wb')); print('done', round(time.time() - t0))
