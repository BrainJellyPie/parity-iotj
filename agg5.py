"""Repair and field conditions on the 22 held-out systems with laws -> out/v5b.json"""
import os, json, glob, pickle, numpy as np
from scipy.stats import wilcoxon
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); L = lambda n: {int(f[-5]): pickle.load(open(f, 'rb')) for f in sorted(glob.glob(O + n + '_[0-9].pkl'))}; HO = json.load(open(O + 'v4.json'))['groups']['HO']; out = {}; nx = len(HO)
RP = {k: v for k, v in L('r3_repair').items() if len(v['single']) == nx}; out['seeds repair'] = len(RP); print('repair seeds', list(RP))
if RP:
    ms = sorted({k[2] for k in RP[min(RP)]['share']}); fam = lambda m: m.split('|')[0]; F = {'PARITY': ['PARITY'], 'Votes': ['Votes'], 'Scorer': ['Scorer'], 'Pairwise': ['Pairs a', 'Pairs b'], 'LightGBM + laws': ['LightGBM + laws'], 'ExtraTrees + laws': ['ExtraTrees + laws'], 'Rule': ['Rule'], 'claimed': ['claimed']}
    vec = lambda k, p, m, j: np.array([np.mean([r['share'][(k, p, m, s)][j] for r in RP.values()]) for s in HO]); P = (0., .01, .02, .05, .1, .2, .3)
    for k in ('unit', 'label'):
        for p in P:
            kk = 'unit' if p == 0 else k; A = {m: vec(kk, p, m, 0) for m in ms}; b = {}
            for f, pre in F.items():
                c = [m for m in ms if fam(m) in pre]
                if f in ('PARITY', 'Votes', 'Scorer'): b[f + ' 0.9'], b[f + ' 0.99'] = f + '|0.9', f + '|0.99'
                else: b[f] = max(c, key=lambda m: A[m].mean())
            out[f'share {k} {p}'] = {f: [float(A[m].mean()), m] for f, m in b.items()}; o = [m for m in ms if fam(m) not in ('PARITY', 'Votes', 'Scorer', 'claimed')]; pv = {m: float(wilcoxon(A['PARITY|0.99' if p < .05 else 'PARITY|0.9'], A[m]).pvalue) if np.any(A['PARITY|0.99' if p < .05 else 'PARITY|0.9'] != A[m]) else 1. for m in o}; w = max(pv, key=pv.get); out[f'share p {k} {p}'] = [w, pv[w]]
            bp = out[f'share {k} {p}']['Pairwise'][1]; d_ = A['PARITY|0.99' if p < .05 else 'PARITY|0.9'] - A[bp]; out[f'pairwise p {k} {p}'] = [pv[bp], float(d_.mean()), int((d_ > 0).sum()), int((d_ < 0).sum())]; print('   against the pairwise classifier at its best setting', k, p, [round(x, 4) for x in out[f'pairwise p {k} {p}']])
            print(k, p, {f: round(100 * v[0], 2) for f, v in out[f'share {k} {p}'].items()}, 'best setting', out[f'share {k} {p}']['Pairwise'][1], '| largest p', w, round(pv[w], 4))
            for pi in ('0.9', '0.99'):
                t = np.array([[r['share'][(kk, p, f'PARITY|{pi}', s)][2:] for s in HO] for r in RP.values()], float).sum((0, 1)); t2 = np.array([[r['share'][(kk, p, f'PARITY|{pi}', s)][2:] for s in HO] for r in RP.values()], float)
                out[f'flags {k} {p} {pi}'] = dict(precision=float(t[0] / max(t[0] + t[1], 1)), recall=float(t[0] / max(t[3], 1)), restored=float(t[2] / max(t[3], 1)), false=float(t[1] / (t[4] - t[3])))
            print('     flags of PARITY', {pi: {a: round(100 * b, 1) for a, b in out[f'flags {k} {p} {pi}'].items()} for pi in ('0.9', '0.99')})
    C = {}; tot = {}
    for r in RP.values():
        for e in r['single']:
            z = e['cat'] >= 0
            for m, x in e['fix'].items():
                h = (x == e['y'])[z]; tot.setdefault(m, []).append(h)
                for c in (0, 1, 2, 3): q = e['cat'][z] == c; C.setdefault((m, c), []).append(h[q])
    T = {m: np.concatenate(v) for m, v in tot.items()}; K = {k: np.concatenate(v) for k, v in C.items()}; n = {c: len(K[('claimed', c)]) for c in (0, 1, 2, 3)}; out['single n'] = n; out['single'] = {}
    for f, pre in F.items():
        c = [m for m in T if fam(m) in pre and not m.endswith('|0.99')]; m = max(c, key=lambda m: T[m].mean()); out['single'][f] = dict(setting=m, all=float(T[m].mean()), **{str(q): float(K[(m, q)].mean()) for q in (0, 1, 2, 3) if n[q]}); print('single', f, m, {a: (round(100 * b, 1) if not isinstance(b, str) else b) for a, b in out['single'][f].items()})
    print('counts by class (0 no law, 1 undetectable, 2 several, 3 one)', n)
FL = {k: v for k, v in L('r3_field').items() if len({q[0] for q in v}) == nx}; out['seeds field'] = len(FL); print('field seeds', list(FL))
if FL:
    M = ('PARITY', 'Pairs + learned weights', 'LightGBM + laws', 'ExtraTrees', 'Scorer')
    def boot(x, n=10000): x = np.asarray(x, float); r = np.random.default_rng(0); b = x[r.integers(0, len(x), (n, len(x)))].mean(1); return [float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
    for kv in sorted({k[1:3] for k in FL[min(FL)]}, key=str):
        A = {m: np.array([np.mean([r[(s, *kv, m)][0] for r in FL.values()]) for s in HO]) for m in M}; out[f'field {kv}'] = {m: boot(a) for m, a in A.items()}; print('field', kv, {m: round(100 * a.mean(), 1) for m, a in A.items()}, 'p', {m: round(float(wilcoxon(A['PARITY'], A[m]).pvalue), 5) for m in M[1:]})
    for kv in (('clean', None), ('separate', None)):
        A = {m: np.array([np.nanmean([r[(s, *kv, m)][1][r[(s, *kv, 'covered')]].mean() if r[(s, *kv, 'covered')].any() else np.nan for r in FL.values()]) for s in HO]) for m in M}; out[f'field covered {kv}'] = {m: boot(a[np.isfinite(a)]) for m, a in A.items()}; print('covered', kv, {m: round(100 * np.nanmean(a), 1) for m, a in A.items()}, 'n', int(np.isfinite(A['PARITY']).sum()), 'p', {m: round(float(wilcoxon(A['PARITY'], A[m]).pvalue), 5) for m in M[1:]})
json.dump(out, open(O + 'v5b.json', 'w'))
