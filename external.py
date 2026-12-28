"""The first ten held-out systems, opened after the method was fixed.
Inclusion rule, fixed before the first evaluation: at least four channels of the vocabulary and at least 256 consecutive samples.
usage: external.py load | run SEED | more SEED | station SEED"""
import sys, os, time, pickle, glob, io, zipfile, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, laws, theory, cv, model as M
F, DATA, W = data.F, data.DATA, data.W; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); EQ = [laws.LN[i] for i in range(laws.NLAW) if laws.KIND[i] == 0]
site = lambda dt, ch, active=None, st=1: dict(dt=dt * st, ch=[(q, F(x)[::st], g) for q, x, g in ch], active=None if active is None else np.asarray(active)[::st])
# The Macapa file: its column names after TEMP_AR are shifted. The order below is fixed by relations that hold in every one of the 22,148 complete hours: minimum <= value <= maximum for
# temperature, dew point and humidity, gust >= mean speed, and humidity computed from temperature and dew point (median error 0.26 points). Under the published names the dew point exceeds the air temperature in every hour.
HEAD = {'TEMP_AR': ('T', 'air temperature'), 'TEMP_MAX_AR': ('Td', 'dew point'), 'TEMP_MIN_AR': ('T', 'maximum temperature'), 'UMIDADE_RELATIVA': ('T', 'minimum temperature'), 'UMIDADE_RELATIVA_MAX': ('Td', 'maximum dew point'), 'UMIDADE_RELATIVA_MIN': ('Td', 'minimum dew point'),
        'PONTO_ORVALHO': ('RH', 'maximum humidity'), 'PONTO_ORVALHO_MAX': ('RH', 'minimum humidity'), 'PONTO_ORVALHO_MIN': ('RH', 'relative humidity'), 'PRESSAO_ATM_NIVEL_ESTACAO': ('p', 'station pressure'), 'VENTO_VELOCIDADE_HORARIA': ('v', 'gust'), 'VENTO_RAJADA_MAX': ('v', 'mean wind speed')}
PUBL = {'TEMP_AR': 'T', 'TEMP_MAX_AR': 'T', 'TEMP_MIN_AR': 'T', 'UMIDADE_RELATIVA': 'RH', 'UMIDADE_RELATIVA_MAX': 'RH', 'UMIDADE_RELATIVA_MIN': 'RH', 'PONTO_ORVALHO': 'Td', 'PONTO_ORVALHO_MAX': 'Td', 'PONTO_ORVALHO_MIN': 'Td', 'PRESSAO_ATM_NIVEL_ESTACAO': 'p', 'VENTO_VELOCIDADE_HORARIA': 'v', 'VENTO_RAJADA_MAX': 'v'}

def macapa():
    from scipy.io import netcdf_file
    h = netcdf_file(glob.glob(DATA + 'z18190705/*.nc')[0], mmap=False); D = {}
    for k, v in h.variables.items():
        a = v[:].astype(float).copy()
        if k != 'time': a[a < -900] = np.nan
        D[k] = a
    return pd.DataFrame(D)

def load(cache=True):
    pk = DATA + 'external.pkl'
    if cache and os.path.exists(pk): return pickle.load(open(pk, 'rb'))
    S = {}; m = macapa()
    S['Macapa Station'] = [site(3600, [(HEAD[k][0], m[k], g) for k, g in (('TEMP_AR', 0), ('TEMP_MAX_AR', 0), ('PONTO_ORVALHO_MIN', 0), ('PRESSAO_ATM_NIVEL_ESTACAO', 0), ('VENTO_RAJADA_MAX', 0), ('VENTO_VELOCIDADE_HORARIA', 1))])]
    import h5py; from scipy.io import netcdf_file
    f = glob.glob(DATA + 'z19028338/*.nc')[0]
    try: h = h5py.File(f); g = lambda k: h[k][:].ravel().astype(float)
    except OSError: h = netcdf_file(f, mmap=False); g = lambda k: h.variables[k][:].ravel().astype(float).copy()
    S['Loess Plateau'] = [site(1800, [('T', g('TBOT') - 273.15, 0), ('RH', g('RH'), 0), ('p', g('PSRF') / 100, 0), ('v', g('WIND'), 0), ('G', g('FSDS'), 0)])]
    z = zipfile.ZipFile(DATA + 'z19454855/ASTI-Network_2019-2020_JJA.zip'); S['Rome Network'] = []
    for n in sorted(i for i in z.namelist() if 'hourly_data/HOURLY' in i and 'MACOS' not in i):
        d = pd.read_csv(z.open(n), sep=None, engine='python'); ch = [('T', d['T'], 0), ('RH', d.UR, 0), ('Td', d.DP, 0), ('p', d.Press_abs, 0), ('v', d.WSpeed, 0)]
        if d.Rad.notna().mean() > .8: ch.append(('G', d.Rad, 0))
        S['Rome Network'].append(site(3600, ch))
    z = zipfile.ZipFile(DATA + 'z24343579/Henties_Bay_Microclimate_Zenodo_Upload_Package_2023_2024.zip'); d = pd.read_csv(z.open([i for i in z.namelist() if i.endswith('data/station_hourly_2023_2024.csv')][0]))
    S['Namib Coast'] = [site(3600, [('T', d.station_temp_C, 0), ('RH', d.station_RH_pct, 0), ('Td', d.station_dewpoint_C, 0), ('VPD', d.station_VPD_kPa * 10, 0), ('p', d.station_abs_pressure_hPa, 0), ('v', d.station_wind_speed_km_h / 3.6, 0), ('G', d.station_solar_W_m2, 0)])]
    d = pd.read_excel(DATA + 'z14832334/MirandaandMiranda_PSInetData.xlsx', sheet_name='10. Meterological data', header=0).iloc[2:]; c = lambda k: [x for x in d.columns if k in str(x)][0]
    S['Beech Forest'] = [site(3600, [('T', d[c('Air temp')], 0), ('RH', d[c('Relative')], 0), ('VPD', F(d[c('Vapor')]) * 10, 0), ('G', d[c('shortwave')], 0), ('v', d[c('Windspeed')], 0)])]
    z = zipfile.ZipFile(DATA + 'gasturb.zip'); S['Gas Turbine'] = []
    for y in range(2011, 2016): d = pd.read_csv(z.open(f'gt_{y}.csv')); S['Gas Turbine'].append(site(3600, [('T', d.AT, 0), ('p', d.AP, 0), ('RH', d.AH, 0), ('P', d.TEY * 1e6, 0), ('ph', d.CDP, 0)]))
    d = pd.read_csv(DATA + 'z21241160/processed_fluke_low_frequency_wide.csv'); S['Jaw Crusher'] = []
    for n, x in d.groupby('sample_id'):
        if len(x) < W: continue
        for a in ('a_l1', 'b_l2', 'c_l3'): S['Jaw Crusher'].append(site(1, [('V', x[f'v_rms_{a}'], 0), ('I', x[f'a_rms_{a}'], 0), ('P', x[f'w_full_{a}'], 0), ('Q', x[f'var_full_{a}'], 0), ('S', x[f'va_full_{a}'], 0), ('PF', x[f'pf_{a}'], 0)], active=F(x[f'a_rms_{a}']) > .1))
    x = pd.ExcelFile(glob.glob(DATA + 'z8012958/*.xlsx')[0]); S['Solar House'] = []
    for s in ('05-Aug-2022', '31-Dec-2022'):
        i, e = x.parse(s + ' - Input Data'), x.parse(s + ' - Experiment'); c = lambda k: e[[n for n in e.columns if str(n).startswith(k)][0]]
        S['Solar House'].append(site(60, [('T', c('T_pvt_in'), 0), ('T', c('T_pvt_out'), 1), ('T', c('T_dhwt_top'), 2), ('flow', c('VFR_sol'), 0), ('P', F(c('e_pvt')) * 1e3, 0), ('G', i[[n for n in i.columns if str(n).startswith('I_tot')][0]], 0)], active=F(c('e_pvt')) > .02))
    d = pd.read_excel(glob.glob(DATA + 'z20117957/*.xlsx')[0]); S['Irish Home'] = [site(300, [('T', d.temperature, 0), ('RH', d.humidity, 0), ('CO2', d.co2, 0), ('lux', d.light, 0)])]
    k = pd.read_csv(DATA + 'kipsala_head.csv'); S['Ventilation Meter'] = []
    for n, x in k.groupby('device'):
        if len(x) < 1000: continue
        for a in '123': S['Ventilation Meter'].append(site(120, [('V', x['U' + a], 0), ('I', x['I' + a], 0), ('P', F(x['P' + a]) * 1e3, 0), ('S', F(x['S' + a]) * 1e3, 0)], active=F(x['I' + a]) > .05))
    pickle.dump(S, open(pk, 'wb')); return S

def bank(sd, n=150):
    p = f'{build.CACHE}external_{sd}.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    S = load(); D = {}
    for i, s in enumerate(S): r = np.random.default_rng([sd, 500 + i]); D[s] = [build.one(S[s], r, laws_=EQ) for _ in range(n)]
    pickle.dump(D, open(p, 'wb')); return D

def models(sd):
    """scorer and reliability network fitted once on all 28 systems. The network learns from the out-of-system scorer outputs of the seven folds"""
    p = f'{build.CACHE}full_{sd}.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    D = build.bank(sd); fi, _ = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); U = {s: fi[g][s] for g, f in enumerate(cv.FOLDS) for s in f}; tr = list(U)
    sc = M.fit_trees(D, tr, seed=sd); rel = M.fit_reliability(D, tr, {s: U[s][0] for s in tr}, {s: U[s][1] for s in tr}, seed=sd, gkw=dict(kinds=(0,)), edge=False); pickle.dump((sc, rel), open(p, 'wb')); return sc, rel

if __name__ == '__main__':
    if sys.argv[1] == 'load':                                             # loader check with the true labels only, no model involved
        S = load(False)
        for s, v in S.items():
            r = np.random.default_rng(1); o = {}
            for _ in range(12):
                d = data.draw(v, r, drop=0)
                for c in laws.compile_checks(d['X'], d['dt'], laws=EQ):
                    if all(d['y'][i] == l for i, l in c['m']): o.setdefault(laws.LN[c['law']], []).append(abs(c['d']) + c['s'])
            print(f'{s:18s} sites {len(v):2d} samples {sum(len(t["ch"][0][1]) for t in v):7d} channels {[q for q, _, _ in v[0]["ch"]]}', {k: round(float(np.median(x)), 4) for k, x in o.items()}, flush=True)
    elif sys.argv[1] in ('run', 'more'):
        import baselines as Z; sd = int(sys.argv[2]); t0 = time.time(); D = build.bank(sd); E = bank(sd); sc, rel = models(sd); tr = data.SYSTEMS; p_ = OUT + f'external_{sd}.pkl'; R = pickle.load(open(p_, 'rb')) if os.path.exists(p_) else {}
        def rec(n, f):
            R[n] = {}
            for s in E:
                b = np.asarray(f(s), float); y = np.concatenate([d['y'] for d in E[s]]); p = np.exp(b - b.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); R[n][s] = dict(y=y, p=p.argmax(1), c=p.max(1), t=p[np.arange(len(y)), y], i=np.concatenate([[k] * len(d['y']) for k, d in enumerate(E[s])]), seen=np.ones(len(y), bool))
            a = [(v['p'] == v['y']).mean() for v in R[n].values()]; print(sd, f'{n:20s} {np.mean(a):.3f}', ' '.join(f'{s[:6]}:{x:.2f}' for s, x in zip(E, a)), f'{time.time() - t0:.0f}s', flush=True); pickle.dump(R, open(OUT + f'external_{sd}.pkl', 'wb'))
        if 'PARITY' not in R: U = {s: M.score_trees(sc, E, s) for s in E}; rec('Scorer', lambda s: U[s][0]); rec('PARITY', lambda s: M.decode(rel, E, s, *U[s], kinds=(0,)))
        B = {'ExtraTrees': Z.et, 'RandomForest': Z.rf, 'LightGBM': Z.gbm, 'Co-occurrence CRF': Z.cooc_crf(Z.et), 'Law matching': Z.law_match(Z.et), 'ExtraTrees + laws': Z.et_law, 'LightGBM + laws': Z.gbm_law, 'TabM': Z.tabm, 'SetTransformer': Z.settf}
        if sys.argv[1] == 'more': B = {'InceptionTime': Z.inception, 'Mantis': Z.mantis(sd)}
        for n, f in B.items():
            if n in R: continue
            if n == 'Mantis': [Z.mantis_embed(E, s, sd) for s in E]
            pr = f(D, tr, sd); rec(n, lambda s: pr(E, s))
    elif sys.argv[1] == 'station':                                        # the published file, column by column: raw values, no metadata
        sd = int(sys.argv[2]); sc, rel = models(sd); m = macapa()[list(HEAD)]; r = np.random.default_rng([sd, 900]); X = m.values.T.astype(float); L = {'T': 'degC', 'Td': 'degC', 'RH': '%', 'p': 'hPa', 'v': 'm/s'}; T = []
        true = np.array([LI[(HEAD[k][0], L[HEAD[k][0]])] for k in HEAD]); pub = np.array([LI[(PUBL[k], L[PUBL[k]])] for k in HEAD])
        while len(T) < 60:
            i = r.integers(0, X.shape[1] - W); x = X[:, i:i + W]
            if np.isfinite(x).mean(1).min() < .95: continue
            x = np.array([np.interp(np.arange(W), np.where(np.isfinite(v))[0], v[np.isfinite(v)]) for v in x]); T.append(build.finish(dict(X=np.array([data.sig(v) for v in x]), y=true.copy(), dt=3600.), EQ))
        E = {'st': T}; U, un = M.score_trees(sc, E, 'st'); B = M.decode(rel, E, 'st', U, un, kinds=(0,)); P = np.exp(B - B.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); P = P.reshape(len(T), len(HEAD), NL); Us = np.exp(U - U.max(1, keepdims=True)); Us /= Us.sum(1, keepdims=True); Us = Us.reshape(P.shape)
        k = list(HEAD); ix = k.index; g = m.dropna()
        def misfit(t, d, h): e = np.exp(laws.LOG_ES(d) - laws.LOG_ES(t)) * 100 / h; return float(np.median(np.abs(np.log(e[(h > 3) & np.isfinite(e) & (e > 0)]))))
        res = dict(cols=k, true=true, pub=pub, P=P.mean(0), Pw=P.argmax(2), Us=Us.mean(0), mis_pub=misfit(g['TEMP_AR'].values, g['PONTO_ORVALHO'].values, g['UMIDADE_RELATIVA'].values), mis_true=misfit(g['TEMP_AR'].values, g['TEMP_MAX_AR'].values, g['PONTO_ORVALHO_MIN'].values), n=len(g), sample={c: g[c].values[2000:2000 + 240] for c in k}); pickle.dump(res, open(OUT + f'station_{sd}.pkl', 'wb'))
        for i, c in enumerate(k): q = P.mean(0)[i]; j = q.argmax(); print(f'{c:28s} published {PUBL[c]:3s} source {HEAD[c][0]:3s} {HEAD[c][1]:22s} decoded {LAB[j]} {q[j]:.2f}  windows right {np.mean(P.argmax(2)[:, i] == true[i]):.2f}')
        print('misfit published', res['mis_pub'], 'source order', res['mis_true'], 'n', res['n'])
