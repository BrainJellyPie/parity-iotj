"""Scale of every law instance under the published labels of the public files. exp(delta) = 1 means that names and units agree with physics."""
import numpy as np, pandas as pd, pickle, glob, json, zipfile, os, warnings; warnings.filterwarnings('ignore')
from units import *; import data, laws, theory
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); DATA = data.DATA; S = data.load(); R = []
con = {l[0]: np.array(l[4]) for l in laws.LAWS}; ACT = {'P', 'S', 'V', 'I', 'PF', 'tau', 'om', 'flow', 'Q'}
def series(name, v):
    q = theory.R[name][2].split(); v = [np.asarray(x, float) for x in v]; ok = np.all([np.isfinite(x) for x in v], 0)
    for x, k in zip(v, q):
        if k in ACT and not (k == 'Q'): ok &= np.abs(x) > .05 * np.nanquantile(np.abs(x), .99)
        if k == 'RH': ok &= (x > 3) & (x < 97)
    if name == 'P=C.flow.dT': ok &= (v[1] - v[2]) > .5
    if ok.sum() < 200: return None
    with np.errstate(all='ignore'): r = theory.R[name][1]([x[ok] for x in v])
    r = r[np.isfinite(r)]; m = np.median(r); c = con[name][np.argmin(np.abs(con[name] - m))]; return float(np.exp(m - c)), float(1.4826 * np.median(np.abs(r - m)))
for s in data.SYSTEMS:
    for si, site in enumerate(S[s]):
        if si >= 6: break
        ch = site['ch']; seen = set()
        for name in theory.R:
            if name == 'P=dE/dt' or (name == 'P=VI' and s not in ('PV Plant', 'Microgrid')): continue      # P = VI is a law of direct current only
            roles = theory.R[name][2].split()
            if len(set(roles)) < len(roles) and name != 'P=C.flow.dT': continue
            gs = {g for q, _, g in ch if q == roles[-1]}
            for g in gs:
                if name == 'P=C.flow.dT' and g != (1 if s == 'Hydraulic Rig' else 0): continue          # the other power column is not the heat carried by this loop
                pick = []
                for k, q in enumerate(roles):
                    c = [x for (qq, x, gg) in ch if qq == q and (gg == g or q in ('p',))] if name != 'P=C.flow.dT' else {'flow': [x for qq, x, gg in ch if qq == 'flow' and gg == (1 if s == 'Hydraulic Rig' else 0)], 'P': [x for qq, x, gg in ch if qq == 'P' and gg == g], 'T': [x for qq, x, gg in ch if qq == 'T' and gg == ((2 - k if s != 'Hydraulic Rig' else k) if k in (1, 2) else 0)]}[q]
                    if not c: break
                    pick.append(c[0])
                if len(pick) < len(roles): continue
                a = series(name, pick)
                if a is not None: R.append(dict(system=s, site=si, law=name, g=g, scale=a[0], spread=a[1]))
# the three published columns whose label disagrees with physics, read as published
q = pd.read_csv(DATA + 'x_airq/AirQualityUCI.csv', sep=';', decimal=',').replace(-200, np.nan).dropna(subset=['T', 'RH', 'AH']); ekpa = np.exp(laws.LOG_ES(q['T'])) * q.RH / 1000; rho = ekpa * 10 * 216.7 / (q['T'] + 273.15)
h = pd.read_csv(glob.glob(DATA + 'z3997750/*.CSV')[0], encoding='latin1', low_memory=False); h = h[h.VEHICLE_LABEL == 'HEV']; F = data.F; tq, om, P = F(h.SCN_MOTORTRQ_adjust), F(h.SCN_MOTORREV), F(h['Electric Motor Power (kW)']); mech = tq * om * 2 * np.pi / 6e4; k = (np.abs(P) > 1) & np.isfinite(mech)
z = zipfile.ZipFile(DATA + 'z3959739/Brazil_STAR_Microgrid_Monitoring.zip'); b = pd.concat([pd.read_csv(z.open(n)) for n in data._csvs(z, 'STAR-A_Battery')]); soc = F(b.SOC); soc = soc[(soc >= 0) & (soc <= 1000)]
u = pd.concat([pd.read_excel(p) for p in sorted(glob.glob(DATA + 'z17107426/*.xlsx'))]); pf = F(u.FP_T); tpf = F(u.P_T) / np.hypot(F(u.P_T), F(u.Q_T))
A = dict(ah_kpa=float(np.median(q.AH / ekpa)), ah_gm3=float(np.median(q.AH / rho)), ah_n=int(len(q)), torque=float(np.median(mech[k] / P[k])), torque_spread=float(1.4826 * np.median(np.abs(mech[k] / P[k] - np.median(mech[k] / P[k])))), torque_n=int(k.sum()), soc_median=float(np.median(soc)), soc_max=float(soc.max()), soc_over100=float((soc > 100).mean()), soc_n=int(len(soc)),
         pf_median=float(np.nanmedian(pf)), pf_over1=float((pf > 1.0001).mean()), pf_n=int(len(pf)), pf_true=float(np.nanmedian(tpf)))
pickle.dump(dict(rows=R, special=A, ah=(np.asarray(q.AH), np.asarray(ekpa), np.asarray(rho)), motor=(mech[k], P[k])), open(OUT + 'audit.pkl', 'wb')); print(json.dumps(A, indent=1)); d = pd.DataFrame(R); print(len(d), 'instances'); g = d.groupby(['system', 'law']).scale.median(); print(g[(g - 1).abs() > .02].round(3).to_string()); print('within 2 %:', ((d.scale - 1).abs() < .02).mean().round(3), 'within 5 %:', ((d.scale - 1).abs() < .05).mean().round(3))
