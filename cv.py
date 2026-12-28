"""Leave-systems-out evaluation. Folds hold whole systems, so a test system never appears in training.
The reliability network is trained on scorer outputs for systems that the scorer has not seen (pair models), which matches what it meets at test time."""
import numpy as np, itertools, time
from units import *; import data, model as M

FOLDS = [['Jena', 'Household', 'Hybrid Car', 'Heat Recovery'], ['Appliances', 'Transformer', 'Trough Plant', 'Wind Farm'], ['Occupancy', 'PV Plant', 'District Heat', 'Steppe Station'],
         ['Air Quality', 'Port', 'Hydraulic Rig', 'Tetouan Grid'], ['Seoul Bike', 'Campus Lab', 'Solar Heat', 'Smart House'], ['Beijing', 'Steel Plant', 'Evaporative AHU', 'Small Turbine'], ['Flux Tower', 'Microgrid', 'Office Plug', 'Fauna Park']]
DEVF = [[s] for s in data.DEV]

def scorer_cv(D, folds, seed=0, fit=M.fit_trees, score=M.score_trees, log=False, **kw):
    allS = [s for f in folds for s in f]; K = len(folds); final, inner = [dict() for _ in folds], [dict() for _ in folds]; t = time.time()
    for g in range(K):
        m = fit(D, [s for s in allS if s not in folds[g]], seed=seed, **kw)
        for s in folds[g]: final[g][s] = score(m, D, s)
    for g, h in itertools.combinations(range(K), 2):
        m = fit(D, [s for s in allS if s not in folds[g] + folds[h]], seed=seed, **kw)
        for s in folds[h]: inner[g][s] = score(m, D, s)
        for s in folds[g]: inner[h][s] = score(m, D, s)
    if log: print('scorer cv', round(time.time() - t), 's', flush=True)
    return final, inner

def decoder_cv(D, folds, final, inner, seed=0, gkw={}, **kw):
    out, models = {}, []
    for g, f in enumerate(folds):
        tr = list(inner[g]); m = M.fit_reliability(D, tr, {s: inner[g][s][0] for s in tr}, {s: inner[g][s][1] for s in tr}, seed=seed, gkw=gkw, **kw); models.append(m)
        for s in f: out[s] = M.decode(m, D, s, *final[g][s], **gkw)
    return out, models

def acc(D, out, seen=None):
    """per-system accuracy: quantity and unit both right; quantity right"""
    r = {}
    for s, b in out.items():
        y = np.concatenate([d['y'] for d in D[s]]); p = b.argmax(1); r[s] = dict(joint=(p == y).mean(), qty=(LQ[p] == LQ[y]).mean())
        if seen is not None: k = seen[s][LQ[y]]; r[s]['seen'] = (p == y)[k].mean() if k.any() else np.nan; r[s]['unseen'] = (p == y)[~k].mean() if (~k).any() else np.nan
    return r

def seen_map(D, folds):
    allS = [s for f in folds for s in f]; q = {s: set(LQ[np.concatenate([d['y'] for d in D[s]])]) for s in allS}
    return {s: np.isin(np.arange(NQ), list(set().union(*[q[t] for t in allS if t not in f]))) for f in folds for s in f}
