"""Collect the results on the 28 training systems and on the first ten held-out systems into out/summary.json. Unit of replication: system (mean over seeds)."""
import os, pickle, json, glob, numpy as np
from scipy.stats import wilcoxon
from units import *; import data
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); L = lambda n: pickle.load(open(OUT + n + '.pkl', 'rb')); SY = data.SYSTEMS
def load(kind):
    """method -> system -> list over seeds of records"""
    R = {}
    for p in sorted(glob.glob(OUT + f'{kind}_[0-9].pkl')):
        sd = int(p[-5])
        for m, r in pickle.load(open(p, 'rb')).items():
            for s, v in r.items(): R.setdefault(m, {}).setdefault(s, {})[sd] = v
    return R
def table(R, f): return {m: np.array([np.mean([f(v) for v in r[s].values()]) for s in SY]) for m, r in R.items()}
joint = lambda v: float((v['p'] == v['y']).mean()); qty = lambda v: float((LQ[v['p']] == LQ[v['y']]).mean())
def unit_given_q(v): k = LQ[v['p']] == LQ[v['y']]; return float((v['p'] == v['y'])[k].mean()) if k.any() else np.nan
def boot(x, n=10000, seed=0):
    """95 % interval of the mean over systems"""
    r = np.random.default_rng(seed); x = np.asarray(x, float); x = x[np.isfinite(x)]; b = x[r.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); m = 0
    for r, i in enumerate(o): m = max(m, min(1, (len(p) - r) * p[i])); q[i] = m
    return q
def main():
    P, B = load('parity'), load('baselines'); R = {**B, **P}
    J, Q, Ug = table(R, joint), table(R, qty), table(R, unit_given_q); new = np.array([s in data.NEW for s in SY]); nol = np.array([s in data.NOLAW for s in SY]); S = dict(systems=SY, new=new.tolist(), nolaw=nol.tolist(), seeds={m: max(len(r[s]) for s in SY) for m, r in R.items()})
    S['joint'] = {m: v.tolist() for m, v in J.items()}; S['qty'] = {m: v.tolist() for m, v in Q.items()}
    S['mean'] = {m: dict(all=boot(v), new=boot(v[new]), dev=boot(v[~new]), law=boot(v[~nol]), nolaw=boot(v[nol]), qty=boot(Q[m]), unit=boot(Ug[m])) for m, v in J.items()}
    sel = lambda k: (lambda v: float((v['p'] == v['y'])[v['seen'] == k].mean()) if (v['seen'] == k).any() else np.nan); S['seen'], S['unseen'] = {m: boot(v) for m, v in table(R, sel(True)).items()}, {m: boot(v) for m, v in table(R, sel(False)).items()}
    ms = [m for m in J if m != 'PARITY']; ref = J['PARITY']
    for tag, k in (('all', np.ones(len(SY), bool)), ('new', new)):
        p = [wilcoxon(ref[k], J[m][k], alternative='two-sided').pvalue if np.any(ref[k] != J[m][k]) else 1. for m in ms]; S['wilcoxon_' + tag] = {m: dict(p=float(a), holm=float(b), wins=int((ref[k] > J[m][k]).sum()), losses=int((ref[k] < J[m][k]).sum())) for m, a, b in zip(ms, p, holm(np.array(p)))}
    if glob.glob(OUT + 'external_[0-9].pkl'):                             # ten systems opened after the method was fixed
        X = load('external'); xs = list(X['PARITY']); XJ = {m: np.array([np.mean([joint(v) for v in r[s].values()]) for s in xs]) for m, r in X.items()}; ms2 = [m for m in XJ if m != 'PARITY']; p = [wilcoxon(XJ['PARITY'], XJ[m]).pvalue for m in ms2]
        S['external'] = dict(systems=xs, joint={m: v.tolist() for m, v in XJ.items()}, mean={m: boot(v) for m, v in XJ.items()}, seeds={m: len(r[xs[0]]) for m, r in X.items()}, test={m: dict(p=float(a), holm=float(b), wins=int((XJ['PARITY'] > XJ[m]).sum()), losses=int((XJ['PARITY'] < XJ[m]).sum())) for m, a, b in zip(ms2, p, holm(np.array(p)))})
    # per quantity, pooled over systems with equal weight per system
    def per_q(m):
        o = {}
        for q in range(NQ):
            a = [np.mean([(v['p'] == v['y'])[LQ[v['y']] == q].mean() for v in R[m][s].values() if (LQ[v['y']] == q).any()]) for s in SY if any((LQ[v['y']] == q).any() for v in R[m][s].values())]; o[QTY[q]] = [float(np.mean(a)), len(a)]
        return o
    S['quantity'] = {m: per_q(m) for m in ('Scorer', 'PARITY', 'ExtraTrees')}
    # channels touched by a true law against the rest
    cov = {int(p[-5]): pickle.load(open(p, 'rb')) for p in sorted(glob.glob(OUT + 'coverage_[0-9].pkl'))}
    if cov:
        S['coverage'] = {s: float(np.mean([(c[s].sum(1) > 0).mean() for c in cov.values()])) for s in SY}; cc = {}
        for m in R:
            r = {}
            for name, f in (('covered', lambda c: c.sum(1) > 0), ('uncovered', lambda c: c.sum(1) == 0)):
                a = [np.nanmean([(v['p'] == v['y'])[f(cov[sd][s])].mean() for sd, v in R[m][s].items() if sd in cov and f(cov[sd][s]).any()] or [np.nan]) for s in SY]; r[name] = boot(a)
            nl = {}
            for k in range(0, 9): z = [(v['p'] == v['y'])[np.minimum(cov[sd][s].sum(1), 8) == k] for s in SY for sd, v in R[m][s].items() if sd in cov]; z = np.concatenate(z); nl[k] = [float(z.mean()) if len(z) else None, len(z)]
            r['by_laws'] = nl; cc[m] = r
        S['covered'] = cc
    if glob.glob(OUT + 'ablations_[0-9].pkl'):
        A = load('ablations'); sds = sorted({sd for m in A.values() for v in m.values() for sd in v}); base = {s: {sd: P['PARITY'][s][sd] for sd in sds if sd in P['PARITY'][s]} for s in SY}; AJ = table({'PARITY': base, **A}, joint); S['ablation_seeds'] = sds
        S['ablation'] = {m: dict(mean=boot(v), diff=boot(v - AJ['PARITY']), p=float(wilcoxon(v, AJ['PARITY']).pvalue) if np.any(v != AJ['PARITY']) else 1.) for m, v in AJ.items()}
        if cov and all('held out: ' + f in A for f in ('humid air', 'electric power', 'rotation', 'heat flow')):
            FAM = ['humid air', 'electric power', 'rotation', 'heat flow', 'energy']; H = {}
            sc = {s: {sd: P['Scorer'][s][sd] for sd in sds} for s in SY}
            for k, f in enumerate(FAM[:4]):
                r = {}
                for n, src in (('scorer', sc), ('held out', A['held out: ' + f]), ('full', base)):
                    a = [np.mean([(v['p'] == v['y'])[cov[sd][s][:, k] > 0].mean() for sd, v in src[s].items() if (cov[sd][s][:, k] > 0).sum() >= 10] or [np.nan]) for s in SY]; r[n] = boot(a) + [int(np.isfinite(a).sum())]
                H[f] = r
            S['heldout'] = H
    if glob.glob(OUT + 'robust_[0-9].pkl'):
        rs = [pickle.load(open(p, 'rb')) for p in sorted(glob.glob(OUT + 'robust_[0-9].pkl'))]; K = {}
        for (s, kind, v, m) in sorted({k for r, _ in rs for k in r}, key=str): K.setdefault((kind, v, m), {})[s] = np.mean([r[(s, kind, v, m)] for r, _ in rs if (s, kind, v, m) in r])
        S['robust'] = [dict(kind=k, v=v, method=m, acc=boot(list(a.values()))) for (k, v, m), a in K.items()]; S['robust_seeds'] = len(rs)
        from sklearn.metrics import roc_auc_score, roc_curve; Z = {}; grid = np.linspace(0, 1, 201); cats = {}
        for _, q in rs:
            lastcat = {}
            for e in q:
                if e['mode'] == 'category': lastcat = e; continue
                key = (e['mode'], e['t'], e['method']); b = e['bad']
                loc = np.mean([e['susp'][(e['i'] == w)].argmax() in np.where(b[e['i'] == w])[0] for w in np.unique(e['i']) if b[e['i'] == w].any()]); f, t, _ = roc_curve(b, e['susp'])
                keep = (e['fix'] == e['claim'])[~b].mean()
                Z.setdefault(key, {}).setdefault(e['system'], []).append((roc_auc_score(b, e['susp']), (e['fix'] == e['y'])[b].mean(), loc, keep, np.interp(grid, f, t)))
                if e['mode'] == 'unit' and e['t'] == 1:
                    cats.setdefault(e['method'], []).append((e['system'], e))
        S['repair'] = [dict(mode=k[0], t=k[1], method=k[2], auroc=boot([np.mean([x[0] for x in v]) for v in d.values()]), fix=boot([np.mean([x[1] for x in v]) for v in d.values()]), locate=boot([np.mean([x[2] for x in v]) for v in d.values()]), keep=boot([np.mean([x[3] for x in v]) for v in d.values()]), roc=np.mean([np.mean([x[4] for x in v], 0) for v in d.values()], 0).tolist()) for k, d in Z.items()]
        # repair by algebraic category of the injected unit mistake
        allc = [[e for e in q if e['mode'] == 'category'] for _, q in rs]; by = {}
        for (_, q), cs in zip(rs, allc):
            cm = {e['system']: e for e in cs}
            for e in q:
                if e['mode'] != 'unit' or e['t'] != 1: continue
                ct = cm[e['system']]['cat']
                for k in range(4):
                    z = ct == k
                    if z.any(): by.setdefault((e['method'], k), []).append(((e['fix'] == e['y'])[z], (e['susp'][z] > .5) if e['method'] != 'Range rule' else (e['susp'][z] > .02)))
        S['category'] = [dict(method=m, cat=k, n=int(sum(len(a) for a, _ in v)), fix=float(np.concatenate([a for a, _ in v]).mean()), detect=float(np.concatenate([b for _, b in v]).mean())) for (m, k), v in by.items()]
    # confidence: selective accuracy and calibration
    S['risk'], S['calib'] = {}, {}
    for m in ('PARITY', 'Scorer', 'ExtraTrees', 'LightGBM + laws', 'TabM', 'SetTransformer'):
        if m not in R: continue
        c = np.concatenate([np.concatenate([v['c'] for v in R[m][s].values()]) for s in SY]); o = np.concatenate([np.concatenate([(v['p'] == v['y']) for v in R[m][s].values()]) for s in SY]); w = np.concatenate([np.full(sum(len(v['c']) for v in R[m][s].values()), 1. / sum(len(v['c']) for v in R[m][s].values())) for s in SY])
        i = np.argsort(-c, kind='stable'); cw = np.cumsum(w[i]) / w.sum(); ca = np.cumsum((w * o)[i]) / np.cumsum(w[i]); g = np.linspace(.02, 1, 99); S['risk'][m] = dict(cov=g.tolist(), acc=np.interp(g, cw, ca).tolist())
        e = np.linspace(0, 1, 11); k = np.clip(np.digitize(c, e) - 1, 0, 9); S['calib'][m] = [[float((w * c)[k == j].sum() / w[k == j].sum()), float((w * o)[k == j].sum() / w[k == j].sum()), float(w[k == j].sum() / w.sum())] if (k == j).any() else None for j in range(10)]; S['calib'][m + ' ECE'] = float(sum(abs(b[0] - b[1]) * b[2] for b in S['calib'][m] if b))
    json.dump(S, open(OUT + 'summary.json', 'w')); return S
if __name__ == '__main__':
    S = main(); order = sorted(S['mean'], key=lambda m: -S['mean'][m]['all'][0])
    for m in order: a = S['mean'][m]; w = S['wilcoxon_all'].get(m, {}); wn = S['wilcoxon_new'].get(m, {}); print(f"{m:22s} seeds {S['seeds'][m]} all {a['all'][0]:.3f} [{a['all'][1]:.3f},{a['all'][2]:.3f}] new {a['new'][0]:.3f} law {a['law'][0]:.3f} nolaw {a['nolaw'][0]:.3f} qty {a['qty'][0]:.3f} seen {S['seen'][m][0]:.3f} unseen {S['unseen'][m][0]:.3f} p {w.get('holm', 1):.1e} W/L {w.get('wins')}/{w.get('losses')} | new p {wn.get('holm', 1):.1e} {wn.get('wins')}/{wn.get('losses')}")
    if 'external' in S:
        X = S['external']
        for m in sorted(X['mean'], key=lambda m: -X['mean'][m][0]): t = X['test'].get(m, {}); print(f"external {m:20s} seeds {X['seeds'][m]} {X['mean'][m][0]:.3f} [{X['mean'][m][1]:.3f},{X['mean'][m][2]:.3f}] holm p {t.get('holm', 1):.1e} W/L {t.get('wins')}/{t.get('losses')}")
