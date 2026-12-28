"""28 public IoT systems. load() returns {system: [site, ...]}; a site is a dict(dt, active, ch=[(quantity, base-unit series, group)]).
draw() cuts one window, assigns a random unit to every channel and shuffles the channel order."""
import glob, io, os, re, zipfile, pickle, warnings
import numpy as np, pandas as pd
from units import *
warnings.filterwarnings('ignore')
DATA = os.path.join(os.environ.get('PARITY_DATA') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'), '')     # raw files, see download_data.py
W = 256
F = lambda s: np.asarray(pd.to_numeric(s, errors='coerce'), float)

def _csvs(z, pat): return sorted(n for n in z.namelist() if re.search(pat, n))

def load(cache=True):
    pk = DATA + 'systems.pkl'
    if cache and os.path.exists(pk): return pickle.load(open(pk, 'rb'))
    S = {}
    site = lambda dt, ch, active=None, st=1: dict(dt=dt * st, ch=[(q, F(x)[::st], g) for q, x, g in ch], active=None if active is None else np.asarray(active)[::st])
    # ---------------------------------------------------------------- air and climate
    j = pd.read_csv(DATA + 'x_jena/jena_climate_2009_2016.csv'); j = j[j['wv (m/s)'] >= 0]
    S['Jena'] = [site(600, [('T', j['T (degC)'], 0), ('Td', j['Tdew (degC)'], 0), ('RH', j['rh (%)'], 0), ('e', j['VPact (mbar)'], 0), ('es', j['VPmax (mbar)'], 0), ('VPD', j['VPdef (mbar)'], 0), ('w', j['sh (g/kg)'], 0), ('rho', j['rho (g/m**3)'] / 1000, 0), ('p', j['p (mbar)'], 0), ('v', j['wv (m/s)'], 0)], st=3)]
    a = pd.read_csv(DATA + 'x_appl/energydata_complete.csv')
    S['Appliances'] = [site(600, [('T', a[f'T{k}'], 0), ('RH', a[f'RH_{k}'], 0), ('T', a[f'T{m}'], 1), ('RH', a[f'RH_{m}'], 1), ('T', a.T_out, 2), ('RH', a.RH_out, 2), ('Td', a.Tdewpoint, 2), ('p', a.Press_mm_hg * 1.33322, 2), ('v', a.Windspeed, 2)], st=3) for k, m in ((1, 2), (3, 4), (5, 7), (8, 9), (2, 8))]
    o = pd.concat([pd.read_csv(DATA + 'x_occ/' + f) for f in ('datatraining.txt', 'datatest.txt', 'datatest2.txt')])
    S['Occupancy'] = [site(60, [('T', o.Temperature, 0), ('RH', o.Humidity, 0), ('w', o.HumidityRatio * 1000, 0), ('CO2', o.CO2, 0), ('lux', o.Light, 0)], st=3)]
    q = pd.read_csv(DATA + 'x_airq/AirQualityUCI.csv', sep=';', decimal=',').replace(-200, np.nan).dropna(subset=['T', 'RH', 'AH'])
    S['Air Quality'] = [site(3600, [('T', q['T'], 0), ('RH', q.RH, 0), ('e', q.AH * 10, 0)])]          # AH is a vapor pressure in kPa (see audit.py)
    s = pd.read_csv(DATA + 'x_seoul/SeoulBikeData.csv', encoding='latin1'); f = lambda k: s[[x for x in s.columns if k in x][0]].astype(float)
    S['Seoul Bike'] = [site(3600, [('T', f('Temperature'), 0), ('RH', f('Humidity'), 0), ('Td', f('Dew point'), 0), ('v', f('Wind speed'), 0), ('G', f('Solar Radiation') / .0036, 0)])]
    S['Beijing'] = []
    for p in sorted(glob.glob(DATA + 'x_bj/in/**/PRSA_Data_*.csv', recursive=True)):
        b = pd.read_csv(p).dropna(subset=['TEMP', 'PRES', 'DEWP', 'WSPM']); S['Beijing'].append(site(3600, [('T', b.TEMP, 0), ('Td', b.DEWP, 0), ('p', b.PRES, 0), ('v', b.WSPM, 0)]))
    S['Smart House'] = []
    for p in sorted(glob.glob(DATA + 'x_sml/*.txt')):
        h = pd.read_csv(p, sep=' ', skiprows=1, header=None)
        for r in (0, 1): S['Smart House'].append(site(900, [('T', h[2 + r], 0), ('RH', h[7 + r], 0), ('CO2', h[5 + r], 0), ('lux', h[9 + r], 0), ('T', h[21], 1), ('RH', h[22], 1), ('G', h[17], 1), ('v', h[13], 1)]))
    t = pd.read_csv(DATA + 'x_tetouan/Tetuan City power consumption.csv'); t.columns = [re.sub(r'\s+', ' ', c) for c in t.columns]
    S['Tetouan Grid'] = [site(600, [('T', t.Temperature, 0), ('RH', t.Humidity, 0), ('v', t['Wind Speed'], 0), ('G', t['general diffuse flows'], 0), ('P', t[f'Zone {k} Power Consumption'] * 1e3, 1), ('P', t[f'Zone {m} Power Consumption'] * 1e3, 2)], st=3) for k, m in ((1, 2), (2, 3), (1, 3))]
    d = pd.read_csv(DATA + 'z21296266/Stats_Meteostation.csv', sep=';'); d = d[(d['Atmospheric Pressure'] > 600) & (d['Air Humidity'] > 1)]
    S['Steppe Station'] = [site(600, [('T', d['Air Temperature'], 0), ('RH', d['Air Humidity'], 0), ('Td', d['Dew point'], 0), ('p', d['Atmospheric Pressure'] * 1.33322, 0), ('v', d['Wind speed'], 0)], st=3)]
    m = pd.read_csv(DATA + 'z11142246/weatherMQ-FP-20240503-commasep.csv')
    S['Fauna Park'] = [site(600, [('T', m.temperature, 0), ('RH', m.relativeHumidity, 0), ('p', m.barometricPressure, 0), ('v', m.windSpeed, 0), ('v', m.windGust, 1)], st=3)]
    t = pd.read_csv(DATA + 'z22839384/tambopata_PE-TNR_halfhourly_2017_2024.csv', low_memory=False).dropna(subset=['TA_1_1_1', 'RH_1_1_1', 'VPD_1_1_1', 'WS_1_1_1', 'SW_IN_1_1_1'])
    S['Flux Tower'] = [site(1800, [('T', t.TA_1_1_1, 0), ('RH', t.RH_1_1_1, 0), ('VPD', t.VPD_1_1_1, 0), ('v', t.WS_1_1_1, 0), ('G', t.SW_IN_1_1_1, 0)])]
    d = pd.read_csv(DATA + 'z10780454/Dataset.csv', sep=';', decimal=',', encoding='latin1', low_memory=False); S['Evaporative AHU'] = []
    for k, m, e in ((1, 6, 1), (3, 7, 1), (5, 9, 2), (2, 8, 1), (6, 10, 4)):
        S['Evaporative AHU'].append(site(60, [('T', d[f'T_{k}'], 0), ('RH', d[f'RH_{k}'], 0), ('w', d[f'AH_{k}'], 0), ('T', d[f'T_{m}'], 1), ('RH', d[f'RH_{m}'], 1), ('w', d[f'AH_{m}'], 1), ('flow', d.Flow_1, 2), ('P', d[f'P_{e}'], 3), ('E', d[f'E_{e}'] * 1e3, 3)], active=F(d.P_1) > 100, st=5))
    z = zipfile.ZipFile(DATA + 'z18524664/RHE_Dataset.zip'); S['Heat Recovery'] = []
    for n in _csvs(z, r'AHU\d_Temp'):
        r = pd.read_csv(z.open(n)); S['Heat Recovery'].append(site(300, [('T', r.T_OA, 0), ('T', r.T_EA, 1), ('T', r.T_SA_aft_RHE, 2), ('flow', r.V_SA, 0), ('flow', r.V_EA, 1)], active=F(r.V_SA) > 500, st=3))
    # ---------------------------------------------------------------- electric power
    h = pd.read_csv(DATA + 'x_house/household_power_consumption.txt', sep=';', na_values='?', low_memory=False).dropna()
    S['Household'] = [site(60, [('P', h.Global_active_power * 1e3, 0), ('Q', h.Global_reactive_power * 1e3, 0), ('V', h.Voltage, 0), ('I', h.Global_intensity, 0)], st=3)]
    t = pd.read_csv(DATA + 'x_steel/Steel_industry_data.csv', encoding='utf-8-sig')
    S['Steel Plant'] = [site(900, [('P', t['Usage_kWh'] * 4000, 0), ('Q', t['Lagging_Current_Reactive.Power_kVarh'] * 4000, 0), ('PF', t['Lagging_Current_Power_Factor'] / 100, 0)])]
    v = pd.read_csv(DATA + 'z14766289/TRUSTPV_2024_Zenodo.csv'); v = v.drop(columns='time').apply(pd.to_numeric, errors='coerce').interpolate(limit=3).dropna(subset=['String1.Power_DC.W', 'String2.Power_DC.W', 'Tracker1.Pyranometer_Gpoa.W/m2'])
    S['PV Plant'] = [site(300, [(q, v[f'String{k}.{n}'], k) for k in (1, 2) for q, n in (('P', 'Power_DC.W'), ('V', 'Voltage_DC.V'), ('I', 'Current_DC.A'))] + [('G', v['Tracker1.Pyranometer_Gpoa.W/m2'], 0), ('T', v['Tracker0.Temp_RTD1.C'], 0)], active=F(v['Tracker1.Pyranometer_Gpoa.W/m2']) > 50)]
    S['Campus Lab'] = []
    for p in sorted(glob.glob(DATA + 'z17107426/*.xlsx')):
        u = pd.read_excel(p)
        for k in 'ABC':
            S['Campus Lab'].append(site(180, [('V', u[f'volt_{k}'], 0), ('I', u[f'I_{k}'], 0), ('P', u[f'P_{k}'] * 1e3, 0), ('Q', u[f'Q_{k}'] * 1e3, 0), ('PF', u[f'FP_{k}'], 0), ('f', u.Frec, 0)], active=F(u[f'I_{k}']) > .05))
    S['Transformer'] = []
    for p in sorted(glob.glob(DATA + 'z7953940/*.xlsx')):
        x = pd.read_excel(p, header=1); x = x.rename(columns={'I rata [A]': 'I Average [A]'}); c = lambda k: [n for n in x.columns if str(n).startswith(k)][0]
        x = x.dropna(subset=[c('P Total'), c('S Total'), c('I Average')]); x = x[F(x[c('S Total')]) > 0]
        S['Transformer'].append(site(60, [('V', x['U [V]'], 0), ('I', x[c('I Average')], 0), ('P', x[c('P Total')], 0), ('Q', x[c('Q [var]')], 0), ('S', x[c('S Total')], 0), ('PF', x['PF.1'], 0), ('f', x[c('F [Hz]')], 0)], st=3))
    z = zipfile.ZipFile(DATA + 'z24477499/dataset.zip'); S['Port'] = []
    for n in _csvs(z, r'/power/D.*_(30|60)sec'):
        x = pd.read_csv(z.open(n), low_memory=False); st = 6 if '_30sec' in n else 3
        for k in '123': S['Port'].append(site(60 if st == 3 else 30, [('V', x[f'Voltage L{k}N Med'], 0), ('I', x[f'Current L{k} Med'], 0), ('P', x[f'Active Power L{k}N Med'], 0), ('Q', x[f'Reactive Power L{k}N Med'], 0), ('S', x[f'Apparent Power L{k}N Med'], 0), ('E', x[f'Active Energy L{k}N Med'], 0), ('f', x['Frequency Med'], 0)], st=st))
    z = zipfile.ZipFile(DATA + 'z3959739/Brazil_STAR_Microgrid_Monitoring.zip'); S['Microgrid'] = []
    for u in 'ABCD':
        x = pd.concat([pd.read_csv(z.open(n)) for n in _csvs(z, rf'STAR-{u}_Battery')]); x = x.apply(pd.to_numeric, errors='coerce').dropna(subset=['Current', 'Voltage', 'Power', 'SOC']); x = x[(x.Voltage > 1e4) & (x.Voltage < 4e4) & x.SOC.between(0, 1000)]
        S['Microgrid'].append(site(60, [('I', x.Current / 1e3, 0), ('V', x.Voltage / 1e3, 0), ('P', x.Power, 0), ('SOC', x.SOC / 10, 0)], active=x.Current.abs().values > 500, st=2))
    z = zipfile.ZipFile(DATA + 'z20846327/DATA.zip'); S['Office Plug'] = []
    for k in (1, 2, 3, 4):
        x = pd.read_csv(z.open(f'electricity/{k}.CSV')); S['Office Plug'].append(site(15, [('V', x.VLN, 0), ('I', x.A, 0), ('P', x.W, 0), ('PF', x.PF, 0), ('f', x.f, 0), ('T', x['T'], 1), ('RH', x.H, 1)], active=x.W.values > 2, st=4))
    # ---------------------------------------------------------------- heat, fluid and rotating machines
    r = pd.read_csv(DATA + 'z18799344/DIGISOLAR_data_2025_filtered.csv', encoding='utf-8-sig', sep=None, engine='python')
    S['Solar Heat'] = [site(60, [('flow', r['01FT101'], 0), ('P', r.Power * 1e3, 0), ('T', r['01TT201'], 0), ('T', r['01TT101'], 1), ('G', r['03IT001'], 0), ('T', r['03TT001'], 2)], active=F(r.Power) > 50, st=5)]
    i = pd.read_csv(DATA + 'z18798441/data_edited.csv', encoding='utf-8-sig', sep=None, engine='python')
    S['Trough Plant'] = [site(3600, [('G', i.DNI, 0), ('flow', i.Flow_rate, 0), ('T', i.te_in, 0), ('T', i.te_out, 1), ('P', i.Q_solar * 1e3, 0), ('P', i.Q_cooling * 1e3, 1)], active=F(i.Q_solar) > 50)]
    S['District Heat'] = []
    x = pd.concat([pd.read_csv(p, sep=None, engine='python') for p in sorted(glob.glob(DATA + 'z7972964/*.csv'))]).apply(pd.to_numeric, errors='coerce')
    for k, m in ((1, 2), (3, 5), (6, 7), (2, 6)):
        S['District Heat'].append(site(600, [(q, x[f'plant{n}_{c}'] * a, n) for n in (k, m) for q, c, a in (('P', 'heat_load', 1e6), ('T', 'temp_feed_flow', 1), ('T', 'temp_back_flow', 1))], active=F(x[f'plant{k}_heat_load']) > 1, st=3))
    y = lambda k: np.loadtxt(DATA + f'x_hyd/{k}.txt').reshape(2205, 60, -1).mean(-1).reshape(-1)
    S['Hydraulic Rig'] = [site(1, [('ph', y('PS1'), 0), ('ph', y('PS3'), 1), ('P', y('EPS1'), 0), ('flow', y('FS1') * .06, 0), ('flow', y('FS2') * .06, 1), ('T', y('TS1'), 0), ('T', y('TS3'), 1), ('T', y('TS4'), 2), ('P', y('CP') * 1e3, 1)], st=23)]
    h = pd.read_csv(glob.glob(DATA + 'z3997750/*.CSV')[0], encoding='latin1', low_memory=False); h = h[h.VEHICLE_LABEL == 'HEV']; S['Hybrid Car'] = []
    for n, x in h.groupby('RUN'):
        if len(x) < 2 * W: continue
        S['Hybrid Car'].append(site(1, [('om', x.SCN_RPM, 0), ('om', x.SCN_GENREV, 1), ('om', x.SCN_MOTORREV, 2), ('tau', x.SCN_GENTRQ_adjust, 1), ('tau', F(x.SCN_MOTORTRQ_adjust) * 2.478, 2), ('P', F(x['Generator Power (kW)']) * 1e3, 1), ('P', F(x['Electric Motor Power (kW)']) * 1e3, 2), ('v', F(x.SPEED_MPH) / 2.23694, 0), ('SOC', x.SCN_SOC, 0), ('T', x.SCN_AMBTEMP, 0)]))
    z = zipfile.ZipFile(DATA + 'z7342466/SMARTEOLE-WFC-open-dataset.zip'); n = _csvs(z, 'SCADA')[0]; S['Wind Farm'] = []
    x = pd.read_csv(z.open(n), usecols=lambda c: re.match(r'(active_power|wind_speed|generator_speed|temperature)_\d_avg', c) is not None)
    for k in '1234567': S['Wind Farm'].append(site(60, [('P', x[f'active_power_{k}_avg'] * 1e3, 0), ('om', x[f'generator_speed_{k}_avg'], 0), ('v', x[f'wind_speed_{k}_avg'], 0), ('T', x[f'temperature_{k}_avg'], 0)], active=F(x[f'active_power_{k}_avg']) > 5, st=5))
    x = pd.read_parquet(DATA + 'z17362783/test.parquet', columns=['segment_id', 'rotor_speed', 'generator_speed', 'generator_temperature', 'wind_speed', 'power_output']); S['Small Turbine'] = []
    for n, g in list(x.groupby('segment_id'))[::3]:
        if len(g) > 5 * W: S['Small Turbine'].append(site(1, [('om', g.rotor_speed, 0), ('om', g.generator_speed, 1), ('T', g.generator_temperature, 0), ('v', g.wind_speed, 0), ('P', g.power_output * 1e3, 0)], active=F(g.power_output) > .05, st=5))
    pickle.dump(S, open(pk, 'wb')); return S

SYSTEMS = ['Jena', 'Appliances', 'Occupancy', 'Air Quality', 'Seoul Bike', 'Beijing', 'Smart House', 'Tetouan Grid', 'Steppe Station', 'Fauna Park', 'Flux Tower', 'Evaporative AHU', 'Heat Recovery',
           'Household', 'Steel Plant', 'PV Plant', 'Campus Lab', 'Transformer', 'Port', 'Microgrid', 'Office Plug',
           'Solar Heat', 'Trough Plant', 'District Heat', 'Hydraulic Rig', 'Hybrid Car', 'Wind Farm', 'Small Turbine']
DEV = ['Jena', 'Appliances', 'Occupancy', 'Air Quality', 'Seoul Bike', 'Beijing', 'Household', 'Steel Plant', 'PV Plant']     # the nine design systems, used for every design decision
NEW = [s for s in SYSTEMS if s not in DEV]
NOLAW = ['Smart House', 'Tetouan Grid', 'Fauna Park', 'Heat Recovery', 'District Heat', 'Wind Farm', 'Small Turbine']       # no library law links their channels
DOMAIN = {**{s: 'air' for s in SYSTEMS[:13]}, **{s: 'power' for s in SYSTEMS[13:21]}, **{s: 'machine' for s in SYSTEMS[21:]}}

def sig(x, n=5):
    """keep n significant digits relative to the channel magnitude, as telemetry encoders do"""
    m = np.nanquantile(np.abs(x), .95); return x if not m > 0 else np.round(x, int(n - 1 - np.floor(np.log10(m))))

def window(sites, rng, active=.3, tries=400, w=W):
    for _ in range(tries):
        s = sites[rng.integers(len(sites))]; n = len(s['ch'][0][1])
        if n < w: continue
        i = rng.integers(0, n - w + 1)
        if s['active'] is not None and s['active'][i:i + w].mean() < active: continue
        X = np.array([x[i:i + w] for _, x, _ in s['ch']])
        bad = ~np.isfinite(X)
        if bad.mean(1).max() > .1: continue
        for c in np.where(bad.any(1))[0]: k = np.arange(w); X[c, bad[c]] = np.interp(k[bad[c]], k[~bad[c]], X[c, ~bad[c]])
        return X, [q for q, _, _ in s['ch']], [g for _, _, g in s['ch']], s['dt']
    raise RuntimeError('no valid window')

def draw(sites, rng, drop=.15, keep=3, units='random', native=None):
    """one anonymous system. Returns dict(X unit-converted C x W, B base units, y labels, g group, dt)"""
    B, q, g, dt = window(sites, rng); C = len(q); k = np.ones(C, bool)
    if drop > 0 and C > keep:
        k = rng.random(C) > drop
        while k.sum() < keep: k[rng.integers(C)] = True
    p = rng.permutation(np.where(k)[0]); y = np.array([LI[(q[c], rng.choice(list(CONV[q[c]])))] for c in p])
    X = np.array([sig(to_unit(l, B[c])) for c, l in zip(p, y)])
    return dict(X=X, B=B[p], y=y, g=np.array(g)[p], dt=dt)
