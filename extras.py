"""Quantities behind the analysis figures and tables. usage: extras.py coverage SEED | residuals | theory | trace"""
import sys, os, time, pickle, json, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, laws, theory, cv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); mode = sys.argv[1]
FAM = ['humid air', 'electric power', 'rotation', 'heat flow', 'energy']; EQ = [i for i in range(laws.NLAW) if laws.KIND[i] == 0]
fam = lambda k: FAM.index(laws.FAMILY[laws.LN[k]])

if mode == 'coverage':
    """for every channel of the bank: how many true law instances touch it, per law family"""
    sd = int(sys.argv[2]); D = build.bank(sd); C = {}
    for s in D:
        r = []
        for d in D[s]:
            a = np.zeros((len(d['y']), len(FAM)), int); y = d['y']; seen = set()
            for c in d['ck']:
                if c['law'] in EQ and all(y[i] == l for i, l in c['m']):
                    k = (c['law'], tuple(sorted(i for i, _ in c['m'])))
                    if k not in seen:
                        seen.add(k)
                        for i, _ in c['m']: a[i, fam(c['law'])] += 1
            r.append(a)
        C[s] = np.concatenate(r)
    pickle.dump(C, open(OUT + f'coverage_{sd}.pkl', 'wb')); print(sd, {s: round(float((c.sum(1) > 0).mean()), 2) for s, c in C.items()})

elif mode == 'residuals':
    """misfit |delta| + sigma of true and of coincidental law matches, with the channel-role test of the gate"""
    D = build.bank(0); T = {i: [] for i in EQ}; Fz = {i: [] for i in EQ}; r = np.random.default_rng(0)
    for s in D:
        for d in D[s][:80]:
            y = d['y']
            for c in d['ck']:
                if c['law'] not in EQ: continue
                m = abs(c['d']) + c['s']; ok = all(y[i] == l for i, l in c['m'])
                if ok: T[c['law']].append(m)
                elif r.random() < .1: Fz[c['law']].append(m)
    pickle.dump(dict(true={laws.LN[i]: np.array(v) for i, v in T.items()}, false={laws.LN[i]: np.array(v) for i, v in Fz.items()}), open(OUT + 'residuals.pkl', 'wb')); print({laws.LN[i]: (len(T[i]), len(Fz[i]), round(float(np.median(T[i])), 4) if T[i] else None) for i in EQ})

elif mode == 'theory':
    """detectability of simultaneous unit errors: algebra at generic points against the change of the misfit on recorded data"""
    S = data.load(); rng = np.random.default_rng(5); R = []; thr = .1; const = {l[0]: np.array(l[4]) for l in laws.LAWS}
    def misfit(name, X, m, lab):
        b = [to_base(lab[i], X[i]) for i in m]
        with np.errstate(all='ignore'): r = theory.R[name][1](b)
        a = np.array([np.abs(X[i]) > .03 * np.abs(X[i]).max() for i, q in zip(m, theory.R[name][2].split()) if q in ('P', 'S', 'V', 'I', 'PF', 'tau', 'om', 'flow')])
        ok = np.isfinite(r) & (np.abs(r) < 200)
        if len(a): ok &= a.all(0)
        if ok.sum() < 32: return 99.
        r = r[ok]; k = const[name]; md = np.median(r); c = k[np.argmin(np.abs(md - k))]; return abs(md - c) + 1.4826 * np.median(np.abs(r - md))
    for s in data.SYSTEMS:
        if s in data.NOLAW + ['Beijing']: continue
        for w in range(14):
            d = data.draw(S[s], rng, drop=0); ck = laws.compile_checks(d['X'], d['dt'], laws=[laws.LN[i] for i in EQ if laws.LN[i] != 'P=dE/dt']); code = theory.Code(ck, d['y'])
            if not code.inst: continue
            clean = [misfit(laws.LN[k], d['X'], m, code.y) for k, m in code.inst]; ch = [i for i in code.cover if code.units(i)]
            for t in range(1, 5):
                if len(ch) < t: continue
                for _ in range(30):
                    cs = rng.choice(ch, t, replace=False); z = code.y.copy()
                    for i in cs: z[i] = rng.choice(code.units(i))
                    R.append(dict(s=s, w=w, t=t, pred=not code.zero(z), meas=max(misfit(laws.LN[k], d['X'], m, z) - c for (k, m), c in zip(code.inst, clean)) > thr))
            if w < 6: R.append(dict(s=s, w=w, t=-1, dist=code.distance(3), nlaw=len(code.inst), cover=len(code.cover), C=len(code.y)))
        q = [r for r in R if r['s'] == s and r['t'] > 0]; print(s, 'agree', round(np.mean([r['pred'] == r['meas'] for r in q]), 3) if q else None, 'pred', round(np.mean([r['pred'] for r in q]), 3) if q else None, 'distance', [r['dist'] for r in R if r['s'] == s and r['t'] == -1], flush=True)
    pickle.dump(R, open(OUT + 'theory.pkl', 'wb'))

elif mode == 'trace':
    """belief in the true label after every message round, and one window in full detail"""
    import torch, model as M; MS = pickle.load(open(build.CACHE + 'decoder_0.pkl', 'rb')); D = build.bank(0); fi, _ = pickle.load(open(build.CACHE + 'scorer_0.pkl', 'rb')); H = {}; acc = {}
    for g, f in enumerate(cv.FOLDS):
        for s in f:
            U, un = fi[g][s]; i = 0; P, A = [], []
            for d in D[s]:
                n = len(d['y']); G = M.Graph([d], U[i:i + n], np.repeat(un[None], n, 0), kinds=(0,)); i += n
                with torch.no_grad(): B = [torch.softmax(b, 1).numpy() for b in MS[g](G, all=True, iters=10)] if G.k else [torch.softmax(MS[g](G), 1).numpy()] * 11
                P.append(np.array([b[np.arange(n), d['y']] for b in B]).T); A.append(np.array([b.argmax(1) == d['y'] for b in B]).T)
            H[s] = np.concatenate(P); acc[s] = np.concatenate(A).mean(0)
    pickle.dump(dict(p=H, acc=acc), open(OUT + 'trace.pkl', 'wb')); print(np.mean([a for a in acc.values()], 0).round(3))
    g, s = next((g, 'Transformer') for g, f in enumerate(cv.FOLDS) if 'Transformer' in f); U, un = fi[g][s]; i = 0; best = None
    for k, d in enumerate(D[s]):                                            # a window with all seven channels whose scorer output is mostly wrong and whose decoding is right
        n = len(d['y']); u = U[i:i + n]; i += n
        if n < 7: continue
        G = M.Graph([d], u, np.repeat(un[None], n, 0), kinds=(0,))
        with torch.no_grad(): B = [torch.softmax(b, 1).numpy() for b in MS[g](G, all=True)]; w = (MS[g].weights(G)).numpy()
        sc = (B[-1].argmax(1) == d['y']).mean() - .5 * (B[0].argmax(1) == d['y']).mean()
        if best is None or sc > best[0]: best = (sc, k, dict(X=d['X'], y=d['y'], B=np.array(B), ck=[(c['law'], c['m'], c['d'], c['s']) for c in d['ck'] if c['law'] in EQ], w=w, ek=G.ek.numpy()))
    pickle.dump(best[2], open(OUT + 'example.pkl', 'wb')); b = best[2]; print('window', best[1], [LAB[l] for l in b['y']], 'scorer', [LAB[l] for l in b['B'][0].argmax(1)], 'decoded', [LAB[l] for l in b['B'][-1].argmax(1)])
