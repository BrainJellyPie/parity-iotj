"""The second set of held-out systems (16 systems with laws). The method, its settings, the laws, and the vocabulary are those of the main evaluation.
Inclusion rule, fixed before any model saw these data: found by the fixed search phrases on Zenodo, open license, at most 250 MB, at least four channels of the vocabulary and at least 256 consecutive samples,
documentation names the quantities of at least one equality law, source not yet used. At most three channels of the same quantity are kept for each site.
usage: external2.py load | run SEED | more SEED"""
import sys, os, time, pickle, glob, io, zipfile, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, laws, cv, model as M, external as X
F, DATA, W = data.F, data.DATA, data.W; OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); EQ = X.EQ
def site(dt, ch, active=None, st=1): return dict(dt=dt * st, ch=[(q, F(x)[::st], g) for q, x, g in ch], active=None if active is None else np.asarray(active)[::st])
def load(cache=True):
    pk = DATA + 'external2.pkl'
    if cache and os.path.exists(pk): return pickle.load(open(pk, 'rb'))
    S = {}; lim = lambda x, lo=-900, hi=1e12: np.where((np.asarray(F(x), float) > lo) & (np.asarray(F(x), float) < hi), np.asarray(F(x), float), np.nan); na = lim
    S['Shabakty Lake'] = []
    for n in ('Nov2024', 'Jul2025'): d = pd.read_csv(DATA + f'z17436940/LI_COR_{n}.csv', encoding='latin1'); S['Shabakty Lake'].append(site(1800, [('T', lim(d.TempAir, -900, 1e3), 0), ('RH', lim(d.RH, -900, 1e3), 0), ('VPD', lim(d.VPD, -900, 1e3) * 10, 0), ('p', lim(d.AtmPressure, -900, 1e3) * 10, 0), ('T', lim(d.PTemp, -900, 1e3), 1)]))
    S['Rewetted Peatland'] = []
    for n in ('Control', 'R1', 'R2'): d = pd.read_csv(DATA + f'z18889593/Flux_and_Biomet_{n}.csv', skiprows=[1, 2], low_memory=False).rename(columns=lambda c: c.replace('_orig', '') if c != 'NEE_orig' else c); S['Rewetted Peatland'].append(site(1800, [('T', d.Tair, 0), ('RH', d.RH, 0), ('VPD', d.VPD, 0), ('G', d.Rg, 0), ('T', d.Tsoil, 1)]))
    d = pd.read_excel(DATA + 'z13328794/Encanto_AZMET.xlsx', sheet_name='Hourly').iloc[1:]; d = d[F(d.iloc[:, 0]) >= 2003]; c = lambda k: na(d[[x for x in d.columns if k in str(x)][0]])
    S['Encanto Golf Course'] = [site(3600, [('T', c('Air Temperature'), 0), ('RH', c('Rel. Humidity'), 0), ('VPD', c('Vapor Pressure Deficit') * 10, 0), ('e', c('Actual Vapor Pressure') * 10, 0), ('Td', c('Dewpoint'), 0), ('G', c('Solar Radiation'), 0), ('v', c('Wind Speed (Ave)'), 0), ('v', c('Max Wind Speed'), 1), ('T', c('4" Soil'), 1)])]
    S['South Greenland'] = []
    for n, dt in (('hill', 900), ('col', 900), ('plain', 300), ('nirs', 300)): d = pd.read_csv(DATA + f'z15388080/meteo_{n}.csv'); S['South Greenland'].append(site(dt, [('T', d.temperature, 0), ('RH', d.RH, 0), ('e', F(d.vapor_pressure) * 10, 0), ('VPD', F(d.VPD) * 10, 0), ('p', d.pressure, 0), ('v', d.wind_speed, 0), ('v', d.gust_speed, 1), ('G', d.radiation, 0)]))
    z = zipfile.ZipFile(DATA + 'z7520090/korea_weather_anomaly_score_dataset.zip'); S['Korean Cities'] = []
    for n in sorted(x for x in z.namelist() if x.endswith('.csv') and 'MACOSX' not in x):
        d = pd.read_csv(z.open(n), encoding='utf-8-sig'); c = lambda k: d[[x for x in d.columns if x.startswith(k)][0]]
        if len(d) >= W: S['Korean Cities'].append(site(86400, [('T', c('Temperature'), 0), ('RH', c('Humidity'), 0), ('e', c('Vapor'), 0), ('Td', c('Dew'), 0), ('p', c('Local air'), 0), ('p', c('Sea'), 1), ('T', c('Ground'), 1)]))
    d = pd.read_csv(DATA + 'z18646715/01_Iyerpadi_Weather_Data.csv'); S['Iyerpadi Station'] = [site(900, [('T', lim(d.temp, -800, 100), 0), ('RH', lim(d.RH, -800), 0), ('Td', lim(d.DewPt, -800, 100), 0), ('v', lim(d.windSpeed, -800, 100), 0), ('v', lim(d.gustSpeed, -800, 100), 1)])]
    d = pd.read_csv(DATA + 'z22250555/Loobos_2023-2024_data_v2.csv', low_memory=False); S['Loobos Forest'] = [site(1800, [('T', d['BM.Tair.382'], 0), ('T', d['BM.Tair.157'], 1), ('T', d['BM.Tair.025'], 2), ('RH', d['BM.RH.382'], 0), ('p', F(d['BM.Pair.382']) * 10, 0), ('rho', d['rho.air'], 0), ('v', d['BM.WS.382'], 0), ('G', d['BM.R.sw.in'], 0)])]
    d = pd.read_csv(DATA + 'z7331957/WaterFluxes_MT_data.csv'); S['Mato Grosso Fluxes'] = [site(86400, [('T', x.Tair, 0), ('RH', F(x.RH) * 100, 0), ('VPD', x.VPD, 0), ('p', F(x.PA) * 10, 0), ('v', x.WS, 0), ('G', F(x.Rg) / 86400, 0), ('T', x.Tsoil, 1)]) for _, x in d.groupby('location')]
    d = pd.read_csv(DATA + 'z18669937/full_dataset_GCB_2026.csv', low_memory=False); S['Drained Peatlands'] = [site(1800, [('T', x.TA, 0), ('RH', x.RH, 0), ('VPD', x.VPD, 0), ('G', x.SW_IN, 0), ('v', x.WS, 0), ('T', x[k], 1)]) for _, x in d.groupby('Site') for k in [max((c for c in d.columns if c.startswith('TS_')), key=lambda c: x[c].notna().mean())] if x[k].notna().mean() > .3]
    z = zipfile.ZipFile(DATA + 'z13626251/CodesandDatasets.zip'); S['Saline Farmland'] = []
    for n, sh in (('Maize_ori', ('sheet1', 'sheet3', 'sheet5', 'shee7')), ('Sunflower_ori', ('SF12019', 'SF12020', 'SF12021', 'SF12022', 'SF22021'))):
        for k, d in pd.read_excel(io.BytesIO(z.read(f'CodesandDatasets/Datasets/{n}.xlsx')), sheet_name=list(sh)).items(): S['Saline Farmland'].append(site(1800, [('T', d['T'], 0), ('RH', d.RH, 0), ('VPD', F(d.VPD) * 10, 0), ('p', F(d.P) * 10, 0), ('v', d.Us, 0), ('G', d.Rs, 0)]))
    P_, V_ = [], []
    for m in ('202511', '202512'):
        for pre, L in (('power', P_), ('vi', V_)):
            z = zipfile.ZipFile(DATA + (f'z25304239/power_{m}.zip' if pre == 'power' else f'z25304317/vi_{m}.zip')); L += [pd.read_csv(z.open(n)) for n in sorted(z.namelist()) if n.endswith('.csv')]
    P_, V_ = [pd.concat(L).assign(timestamp=lambda x: pd.to_datetime(x.timestamp)).sort_values('timestamp') for L in (P_, V_)]; d = pd.merge_asof(V_, P_, on='timestamp', direction='nearest', tolerance=pd.Timedelta('10s')); S['Rooftop PV'] = []
    for k in [c[:-4] for c in V_.columns if c.endswith('_Idc')]:
        i, pdc = F(d[k + '_Idc']), F(d[k + '_Pdc']); on = np.asarray(pdc) > 20
        if on.sum() > 500 and np.nanmedian(np.asarray(F(d[k + '_Vac']), float)) > 100: S['Rooftop PV'].append(site(300, [('V', d[k + '_Vdc'], 0), ('I', i, 0), ('P', pdc, 0), ('V', d[k + '_Vac'], 1), ('I', d[k + '_Iac'], 1), ('P', d[k + '_Pac'], 1), ('PF', d[k + '_PF'], 1)], active=on))
    d = pd.read_excel(DATA + 'z15556192/EV-MAHP.xlsx', sheet_name=0); d.columns = [str(c).strip() for c in d.columns]; S['Car Charger'] = [site(60, [('V', x['Vrms (V)'], 0), ('I', x['Fundamental Current (A)'], 0), ('P', x['Total Active Power (W)'], 0), ('S', x['Total Apparent Power (VA)'], 0), ('Q', x['Total Reactive Power (VAr)'], 0), ('f', x['Frequency (Hz)'], 0)]) for _, x in d.groupby('Charging Session') if len(x) >= W]
    z = zipfile.ZipFile(DATA + 'z14065331/dataset_merged.zip'); S['Charging Laboratory'] = []
    for n in sorted(z.namelist()):
        if not n.endswith('.csv') or '_AC_' not in n: continue
        d = pd.read_csv(z.open(n), sep=';', skiprows=[1], low_memory=False); t = [c[10:] for c in d.columns if c.startswith('P_kocos')]
        for a in [c[len('P_kocos'):] for c in d.columns if c.startswith('P_kocos')]:
            g = lambda k: d[k + '_kocos' + a]
            if not all(k + '_kocos' + a in d for k in ('Q', 'I_L1', 'I_L2', 'I_L3', 'V_L1', 'V_L2', 'V_L3', 'T')): continue
            on = np.abs(F(g('P'))) > .5
            if on.sum() < 2000: continue
            S['Charging Laboratory'].append(site(.5, [('V', g('V_L1'), 0), ('V', g('V_L2'), 1), ('V', g('V_L3'), 2), ('I', g('I_L1'), 0), ('I', g('I_L2'), 1), ('I', g('I_L3'), 2), ('P', F(g('P')) * 1e3, 0), ('Q', F(g('Q')) * 1e3, 0), ('T', g('T'), 0)], active=on, st=4))
    S['Household Meter'] = [site(1, [('V', d.v, 0), ('I', d.i, 0), ('P', d.p, 0), ('E', d.e, 0), ('f', d.f, 0), ('PF', d.pf, 0)], st=10) for n in ('raw1s_dev_20261030_20261102', 'raw1s_dev_20261103_20261106') for d in [pd.read_parquet(DATA + f'z24218763/{n}.parquet').sort_values('t')]]
    z = zipfile.ZipFile(DATA + 'z23184420/experimental_data.zip'); S['Compressor Heat Recovery'] = []
    for n in sorted(x for x in z.namelist() if x.endswith('.csv')): d = pd.read_csv(z.open(n)); S['Compressor Heat Recovery'].append(site(1, [('T', d.water_temp_hot_C, 0), ('T', d.water_temp_cold_C, 1), ('T', d.oil_temp_hot_C, 2), ('flow', F(d.water_flow_L_min) * .06, 0), ('P', F(d.water_thermal_power_kW) * 1e3, 0), ('P', F(d.electrical_power_kW) * 1e3, 1), ('I', d.compressor_current_A, 1), ('ph', d.network_pressure_bar, 0)], active=np.asarray(F(d.water_thermal_power_kW)) > 1, st=5))
    x = pd.read_excel(DATA + 'z4746415/cooling_july_october.xlsx', header=None); h = [i for i in range(80, 100) if str(x.iloc[i, 1]) == 'DateTime'][0]; d = x.iloc[h + 1:].copy(); d.columns = [str(c) for c in x.iloc[h]]; S['Laboratory Building'] = []
    for a, b, c, s1, s2 in (('HVAC_ENF1_CVM', 'HVAC_CP301', 'HVAC_WP301', 'HVAC_SP301', 'HVAC_SP302'), ('HVAC_ENF2_CVM', 'HVAC_CP401', 'HVAC_WP401', 'HVAC_SP401', 'HVAC_SP402')):
        g = lambda k: d[a + '.' + k]; S['Laboratory Building'].append(site(600, [('V', g('V_III'), 0), ('I', g('I_III'), 0), ('P', g('W'), 0), ('Q', g('VAr'), 0), ('S', g('VA'), 0), ('PF', g('PF_III'), 0), ('f', g('Hz'), 0), ('flow', F(d[b + '.PV']) / 1e3, 1), ('T', d[s1 + '.PV'], 1), ('T', d[s2 + '.PV'], 2), ('P', d[c + '.W'], 1), ('T', d['HVAC_STA.PV'], 3)], active=np.asarray(F(g('W'))) > 2000))
    for a, b, c in (('F0N2_FCM1', 'C5', 'W5'), ('F0N2_FCM2', 'C6', 'W6')): S['Laboratory Building'].append(site(600, [('flow', F(d[f'{a}_{b}.PV']) / 1e3, 0), ('T', d[a + '_ST1.PV'], 0), ('T', d[a + '_ST2.PV'], 1), ('P', d[f'{a}_{c}.W'], 0), ('T', d[a + '.PV'], 2)], active=np.asarray(F(d[f'{a}_{b}.PV'])) > 50))
    pickle.dump(S, open(pk, 'wb')); return S
def bank(sd, n=150):
    p = f'{build.CACHE}external2_{sd}.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    S = load(); D = {}
    for i, s in enumerate(S): r = np.random.default_rng([sd, 900 + i]); D[s] = [build.one(S[s], r, laws_=EQ) for _ in range(n)]
    pickle.dump(D, open(p, 'wb')); return D
if __name__ == '__main__':
    if sys.argv[1] == 'load':                                             # loader check with the true labels only, no model involved
        S = load(False)
        for s, v in S.items():
            r = np.random.default_rng(1); o = {}; er = None
            try:
                for _ in range(12):
                    d = data.draw(v, r, drop=0)
                    for c in laws.compile_checks(d['X'], d['dt'], laws=EQ):
                        if all(d['y'][i] == l for i, l in c['m']): o.setdefault(laws.LN[c['law']], []).append(abs(c['d']) + c['s'])
            except Exception as e: er = repr(e)[:200]
            print(f'{s:26s} sites {len(v):2d} samples {sum(len(t["ch"][0][1]) for t in v):7d}', [(q, *(round(float(a), 2) for a in np.nanquantile(np.asarray(x, float), [.05, .5, .95]))) for q, x, _ in v[0]['ch']], {k: (len(x), round(float(np.median(x)), 4)) for k, x in o.items()}, er or '', flush=True)
    elif sys.argv[1] in ('run', 'more'):
        import baselines as Z; sd = int(sys.argv[2]); t0 = time.time(); D = build.bank(sd); E = bank(sd); print('windows', round(time.time() - t0), flush=True); sc, rel = X.models(sd); tr = data.SYSTEMS; p_ = OUT + f'external2_{sd}.pkl'; R = pickle.load(open(p_, 'rb')) if os.path.exists(p_) else {}
        def rec(n, f):
            R[n] = {}
            for s in E:
                b = np.asarray(f(s), float); y = np.concatenate([d['y'] for d in E[s]]); p = np.exp(b - b.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); R[n][s] = dict(y=y, p=p.argmax(1), c=p.max(1), t=p[np.arange(len(y)), y], i=np.concatenate([[k] * len(d['y']) for k, d in enumerate(E[s])]), seen=np.ones(len(y), bool))
            a = [(v['p'] == v['y']).mean() for v in R[n].values()]; print(sd, f'{n:20s} {np.mean(a):.3f}', ' '.join(f'{s[:6]}:{x:.2f}' for s, x in zip(E, a)), f'{time.time() - t0:.0f}s', flush=True); pickle.dump(R, open(p_, 'wb'))
        if 'PARITY' not in R: U = {s: M.score_trees(sc, E, s) for s in E}; rec('Scorer', lambda s: U[s][0]); rec('PARITY', lambda s: M.decode(rel, E, s, *U[s], kinds=(0,)))
        B = {'LightGBM + laws': Z.gbm_law, 'ExtraTrees + laws': Z.et_law, 'Law matching': Z.law_match(Z.et), 'ExtraTrees': Z.et, 'LightGBM': Z.gbm, 'RandomForest': Z.rf, 'Co-occurrence CRF': Z.cooc_crf(Z.et), 'TabM': Z.tabm, 'SetTransformer': Z.settf}
        if sys.argv[1] == 'more': B = {'InceptionTime': Z.inception, 'Mantis': Z.mantis(sd)}
        for n, f in B.items():
            if n in R: continue
            if n == 'Mantis': [Z.mantis_embed(E, s, sd) for s in E]
            pr = f(D, tr, sd); rec(n, lambda s: pr(E, s))
        print('done')
