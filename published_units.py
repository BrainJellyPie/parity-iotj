"""Accuracy when every channel arrives in the unit in which its data set publishes it. usage: published_units.py bank SEED | run SEED
Set A: models trained on windows with random units, tested on windows with published units. Set B: trained and tested on windows with published units."""
import sys, os, time, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X
from multiprocessing import Pool
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); EQ = X.EQ
D_ = dict(T='degC', Td='degC', RH='%', e='hPa', es='hPa', VPD='hPa', w='g/kg', rho='kg/m3', p='hPa', v='m/s', G='W/m2', P='W', Q='var', S='VA', V='V', I='A', PF='frac', f='Hz', flow='m3/h', tau='Nm', om='rpm', ph='bar', CO2='ppm', lux='lx', SOC='%', E='Wh')
N_ = {'Jena': dict(rho='g/m3'), 'Appliances': dict(p='mmHg'), 'Occupancy': dict(w='kg/kg'), 'Air Quality': dict(e='kPa'), 'Tetouan Grid': dict(P='kW'), 'Steppe Station': dict(p='mmHg'), 'Evaporative AHU': dict(E='kWh'), 'Household': dict(P='kW', Q='kvar'), 'Steel Plant': dict(P='kW', Q='kvar', PF='%'),
      'Campus Lab': dict(P='kW', Q='kvar'), 'Microgrid': dict(I='mA', V='mV'), 'Solar Heat': dict(P='kW'), 'Trough Plant': dict(P='kW'), 'District Heat': dict(P='MW'), 'Hybrid Car': dict(P='kW', v='mph'), 'Wind Farm': dict(P='kW'), 'Small Turbine': dict(P='kW'), 'Hydraulic Rig': dict(flow='L/min'),
      'Loess Plateau': dict(T='K'), 'Namib Coast': dict(VPD='kPa', v='km/h'), 'Beech Forest': dict(VPD='kPa'), 'Gas Turbine': dict(P='MW'), 'Solar House': dict(P='kW'), 'Ventilation Meter': dict(P='kW', S='kVA')}
unit = lambda s, q: LI[(q, {**D_, **N_.get(s, {})}[q])]
def window(a):
    s, sites, sd, i, n = a; r = np.random.default_rng([sd, 4000 + i]); o = []
    for _ in range(n):
        d = data.draw(sites, r); y = np.array([unit(s, LAB[l][0]) for l in d['y']]); d['y'] = y; d['X'] = np.array([data.sig(to_unit(l, b)) for l, b in zip(y, d['B'])]); o.append(build.finish(d, EQ))
    return s, o
def bank(sd, n=150):
    p = f'{build.CACHE}published_{sd}.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    S = {**data.load(), **X.load()}
    with Pool(2) as P: R = dict(P.imap_unordered(window, [(s, S[s], sd, i, n) for i, s in enumerate(S)]))
    pickle.dump(R, open(p, 'wb')); return R
if __name__ == '__main__':
    sd = int(sys.argv[2]); t0 = time.time(); N = bank(sd); print('bank', round(time.time() - t0), 's', flush=True)
    if sys.argv[1] == 'bank': sys.exit()
    import baselines as Z; D = build.bank(sd); F = cv.FOLDS; ext = [s for s in N if s not in data.SYSTEMS]; out = OUT + f'published_{sd}.pkl'; R = pickle.load(open(out, 'rb')) if os.path.exists(out) else {}
    MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); yv = lambda s: np.concatenate([d['y'] for d in N[s]])
    def put(tag, m, s, b): R.setdefault(tag, {}).setdefault(m, {})[s] = dict(y=yv(s), p=np.asarray(b).argmax(1))
    def show(tag, m): a = {s: (v['p'] == v['y']).mean() for s, v in R[tag][m].items()}; print(tag, f"{m:20s} main {np.mean([a[s] for s in data.SYSTEMS if s in a]):.3f} external {np.mean([a[s] for s in ext]) if ext[0] in a else -1:.3f} {time.time() - t0:.0f}s", flush=True); pickle.dump(R, open(out, 'wb'))
    B = {'ExtraTrees': Z.et, 'LightGBM': Z.gbm, 'Co-occurrence CRF': Z.cooc_crf(Z.et), 'Law matching': Z.law_match(Z.et), 'ExtraTrees + laws': Z.et_law, 'LightGBM + laws': Z.gbm_law}
    for tag, T in (('A', D), ('B', N)):
        if tag in R and 'LightGBM + laws' in R[tag]: continue
        if tag == 'A':
            sc = [M.fit_trees(D, [s for s in data.SYSTEMS if s not in f], seed=sd) for f in F]; rel = MS; fs, fr = X.models(sd)
            U = {s: M.score_trees(sc[g], N, s) for g, f in enumerate(F) for s in f}
        else:
            fi, inn = cv.scorer_cv(T, F, sd); _, rel = cv.decoder_cv(T, F, fi, inn, sd, edge=False, gkw=dict(kinds=(0,))); U = {s: fi[g][s] for g, f in enumerate(F) for s in f}
            fs = M.fit_trees(T, data.SYSTEMS, seed=sd); fr = M.fit_reliability(T, data.SYSTEMS, {s: U[s][0] for s in U}, {s: U[s][1] for s in U}, seed=sd, gkw=dict(kinds=(0,)), edge=False)
        for g, f in enumerate(F):
            for s in f: put(tag, 'Scorer', s, U[s][0]); put(tag, 'PARITY', s, M.decode(rel[g], N, s, *U[s], kinds=(0,)))
        for s in ext: u = M.score_trees(fs, N, s); put(tag, 'Scorer', s, u[0]); put(tag, 'PARITY', s, M.decode(fr, N, s, *u, kinds=(0,)))
        show(tag, 'Scorer'); show(tag, 'PARITY')
        for n, fit in B.items():
            for f in F:
                pr = fit(T, [s for s in data.SYSTEMS if s not in f], sd)
                for s in f: put(tag, n, s, pr(N, s))
            pr = fit(T, data.SYSTEMS, sd); [put(tag, n, s, pr(N, s)) for s in ext]; show(tag, n)
