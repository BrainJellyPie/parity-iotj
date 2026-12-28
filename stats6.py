"""Confidence and calibration on the 22 held-out systems with laws -> out/v5c.json"""
import os, json, pickle, numpy as np
O = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); HO = json.load(open(O + 'v4.json'))['groups']['HO']; R = {}
for sd in (0, 1, 2):
    for n in ('external', 'external2', 'r2_pairs', 'r2_added'):
        for m, r in pickle.load(open(O + f'{n}_{sd}.pkl', 'rb')).items():
            if m in ('PARITY', 'Pairs + learned weights', 'LightGBM + laws', 'ExtraTrees + laws', 'Scorer'):
                for s, v in r.items(): R.setdefault(m, {}).setdefault(s, {})[sd] = v
out = {}
for m in R:
    print(m, len([s for s in HO if s in R[m]]), R[m][HO[0]][0].keys()); o = []
    if 'c' not in R[m][HO[0]][0]: continue
    for th in (.5, .8, .9, .95): a = [np.concatenate([v['c'] >= th for v in R[m][s].values()]) for s in HO]; b = [np.concatenate([(v['p'] == v['y'])[v['c'] >= th] for v in R[m][s].values()]) for s in HO]; o.append((th, 100 * float(np.mean([x.mean() for x in a])), 100 * float(np.mean([x.mean() for x in b if len(x) >= 20])), len([1 for x in b if len(x) >= 20])))
    c = np.concatenate([v['c'] for s in HO for v in R[m][s].values()]); h = np.concatenate([v['p'] == v['y'] for s in HO for v in R[m][s].values()]); q = np.clip((c * 10).astype(int), 0, 9); cal = [[float(c[q == k].mean()), float(h[q == k].mean()), float((q == k).mean())] for k in range(10) if (q == k).sum() > 50]
    ece = sum(z[2] * abs(z[0] - z[1]) for z in cal); out[m] = dict(conf=o, cal=cal, ece=ece); print(m, [(a, round(b, 1), round(c, 1), n) for a, b, c, n in o], 'ECE', round(ece, 3)); print('   ', [[round(x, 2) for x in z] for z in cal])
    # most confident share of labels at equal coverage: accuracy of the most confident 43 % per system
    for q0 in (.43,): acc = [np.mean([(v['p'] == v['y'])[np.argsort(-v['c'])[:int(q0 * len(v['c']))]].mean() for v in R[m][s].values()]) for s in HO]; out[m]['top43'] = float(np.mean(acc)); print('    accuracy of the most confident 43 %', round(100 * np.mean(acc), 1))
json.dump(out, open(O + 'v5c.json', 'w'))
