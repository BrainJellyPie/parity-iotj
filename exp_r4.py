"""Comparison methods with larger models. usage: exp_r4.py SEED"""
import os, sys, time, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, external as X, baselines as Z, lightgbm as lgb
from sklearn.ensemble import ExtraTreesClassifier
sd = int(sys.argv[1]); t0 = time.time(); D = build.bank(sd); E = X.bank(sd); F = cv.FOLDS; A = {**D, **E}; R = {}
V = {'LightGBM + laws, 200 rounds, 31 leaves': Z.skl(lambda s: lgb.LGBMClassifier(n_estimators=200, learning_rate=.1, num_leaves=31, min_child_samples=20, min_child_weight=.1, reg_lambda=1., max_delta_step=1., verbose=-1, n_jobs=1, random_state=s), 'law'), 'ExtraTrees + laws, 1000 trees': Z.skl(lambda s: ExtraTreesClassifier(1000, min_samples_leaf=3, n_jobs=1, random_state=s), 'law')}
for n, fit in V.items():
    for f in F + [list(E)]:
        ext = f[0] in E; pr = fit(D, data.SYSTEMS if ext else [s for s in data.SYSTEMS if s not in f], sd)
        for s in f: y = np.concatenate([d['y'] for d in A[s]]); R.setdefault(n, {})[s] = float((pr(A, s).argmax(1) == y).mean())
        print(n, len(R[n]), round(np.mean(list(R[n].values())), 3), round(time.time() - t0), flush=True); pickle.dump(R, open(X.OUT + f'r1_larger_{sd}.pkl', 'wb'))
print('done')
