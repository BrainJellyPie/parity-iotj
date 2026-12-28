"""Main evaluation on the 28 training systems, 7 folds of whole systems. usage: main.py SEED parity|baselines|ablations"""
import sys, os, time, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, model as M, baselines as Z
sd = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else 'parity'; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); os.makedirs(OUT, exist_ok=True)
D = build.bank(sd); F = cv.FOLDS; seen = cv.seen_map(D, F); t0 = time.time(); PK = build.CACHE + f'scorer_{sd}.pkl'
R = pickle.load(open(OUT + f'{mode}_{sd}.pkl', 'rb')) if mode in ('baselines', 'ablations') and os.path.exists(OUT + f'{mode}_{sd}.pkl') else {}
def rec(name, out, keep=False):
    """store predictions of every channel: arg max, its probability, probability of the true label"""
    a = cv.acc(D, out, seen); g = lambda k: np.nanmean([v[k] for v in a.values()]); R[name] = {}
    for s, b in out.items():
        b = np.asarray(b, float); y = np.concatenate([d['y'] for d in D[s]]); p = np.exp(b - b.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); i = np.concatenate([[k] * len(d['y']) for k, d in enumerate(D[s])])
        R[name][s] = dict(y=y, p=p.argmax(1), c=p.max(1), t=p[np.arange(len(y)), y], i=i, seen=seen[s][LQ[y]])
    n = [a[s]['joint'] for s in data.NEW]; print(f"{sd} {name:26s} joint {g('joint'):.3f} (new19 {np.mean(n):.3f}) qty {g('qty'):.3f} seen {g('seen'):.3f} unseen {g('unseen'):.3f} {time.time() - t0:.0f}s", flush=True)
    pickle.dump(R, open(OUT + f'{mode}_{sd}.pkl', 'wb'))
DEC = dict(edge=False, gkw=dict(kinds=(0,)))                # fixed after the design study on the nine design systems (dev2.py, dev_rounds.py)
def scorer():
    if os.path.exists(PK): return pickle.load(open(PK, 'rb'))
    r = cv.scorer_cv(D, F, sd, log=True); pickle.dump(r, open(PK, 'wb')); return r
def base_cv(fit, seed):
    out = {}
    for f in F:
        pr = fit(D, [s for g in F for s in g if s not in f], seed)
        for s in f: out[s] = pr(D, s)
    return out

if __name__ == '__main__':
    if mode == 'parity':
        fi, inn = scorer(); rec('Scorer', {s: fi[g][s][0] for g, f in enumerate(F) for s in f}); o, ms = cv.decoder_cv(D, F, fi, inn, sd, **DEC); rec('PARITY', o); pickle.dump(ms, open(build.CACHE + f'decoder_{sd}.pkl', 'wb'))
    elif mode == 'ablations':
        import laws; fi, inn = scorer()
        V = {'fixed kernel': dict(learned=False), 'no testability gate': dict(gate=False), 'learned edge features': dict(edge=True), 'with inequality laws': dict(gkw=dict(kinds=(0, 1))), 'one message round': dict(iters=1)}
        for n, k in V.items():
            if n in R: continue
            o, _ = cv.decoder_cv(D, F, fi, inn, sd, **{**DEC, **k}); rec(n, o)
        if 'no cross-fitting' not in R:
          ins = []                                                                       # reliability network trained on scorer outputs for the scorer's own training systems
          for g in range(len(F)): tr = [s for h, f in enumerate(F) for s in f if h != g]; m = M.fit_trees(D, tr, seed=sd); ins.append({s: M.score_trees(m, D, s) for s in tr})
          o, _ = cv.decoder_cv(D, F, fi, ins, sd, **DEC); rec('no cross-fitting', o)
        if 'raw scorer + decoder' not in R: ro, ri = cv.scorer_cv(D, F, sd, fit=M.fit_raw, score=M.score_raw); rec('raw scorer', {s: ro[g][s][0] for g, f in enumerate(F) for s in f}); o, _ = cv.decoder_cv(D, F, ro, ri, sd, **DEC); rec('raw scorer + decoder', o)
        fam = {k: [i for i, n in enumerate(laws.LN) if laws.FAMILY[n] == k] for k in set(laws.FAMILY.values())}
        def held(fm):                                                                  # a law family that the reliability network never sees in training
            tr = [i for i in range(laws.NLAW) if i not in fam[fm]]; out = {}
            for g, f in enumerate(F):
                T = list(inn[g]); m = M.fit_reliability(D, T, {s: inn[g][s][0] for s in T}, {s: inn[g][s][1] for s in T}, seed=sd, gkw=dict(kinds=(0,), law_mask=tr), edge=False)
                for s in f: out[s] = M.decode(m, D, s, *fi[g][s], kinds=(0,))
            return out
        for fm in ('humid air', 'electric power', 'rotation', 'heat flow'):
            if 'held out: ' + fm not in R: rec('held out: ' + fm, held(fm))
    elif mode == 'baselines':
        B = {'RandomForest': Z.rf, 'ExtraTrees': Z.et, 'LightGBM': Z.gbm, 'TabM': Z.tabm, 'SetTransformer': Z.settf, 'InceptionTime': Z.inception, 'Mantis': Z.mantis(sd), 'Co-occurrence CRF': Z.cooc_crf(Z.et), 'LightGBM + laws': Z.gbm_law, 'ExtraTrees + laws': Z.et_law, 'Law matching': Z.law_match(Z.et)}
        only = os.environ.get('PARITY_ONLY', '').split(',') if os.environ.get('PARITY_ONLY') else list(B)      # optional subset of methods
        for n, f in B.items():
            if n not in R and n in only: rec(n, base_cv(f, sd))
