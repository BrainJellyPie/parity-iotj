"""Law compiler. Every law is a linear relation between lifted log-atoms, log C = log R1 + log R2 + log R3 + const.
compile_checks(X) enumerates (channel, label) tuples that satisfy a law and returns check nodes with law-agnostic evidence features."""
import numpy as np, numba as nb
from units import *

KT = 128                                   # time points used per residual
LOG_ES = lambda T: np.log(6.112) + 17.62 * T / (243.12 + T)      # Magnus form, hPa
S3 = np.log(np.sqrt(3.)); L3 = np.log(3.)
# name, kind, right-hand atoms, left-hand atom, allowed constants, tolerance of the law itself
LAWS = [
    ('Td|T,RH',      'eq', ['esT', 'lRH'],           'esTd', [0.], .01),
    ('e|T,RH',       'eq', ['esT', 'lRH'],           'le',   [0.], .01),
    ('e|Td',         'eq', ['esTd'],                 'le',   [0.], .01),
    ('es|T',         'eq', ['esT'],                  'les',  [0.], .01),
    ('VPD|T,RH',     'eq', ['esT', 'l1RH'],          'lVPD', [0.], .02),
    ('VPD|es,RH',    'eq', ['les', 'l1RH'],          'lVPD', [0.], .02),
    ('e|es,RH',      'eq', ['les', 'lRH'],           'le',   [0.], .01),
    ('VPD|es,e',     'eq', ['es-e'],                 'lVPD', [0.], .02),
    ('w|e,p',        'eq', ['le', 'l1/p'],           'lw',   [np.log(622.) + .004], .01),
    ('w|Td,p',       'eq', ['esTd', 'l1/p'],         'lw',   [np.log(622.) + .004], .01),
    ('w|T,RH',       'eq', ['esT', 'lRH'],           'lw',   [np.log(622. / 1008.)], .04),
    ('w|Td',         'eq', ['esTd'],                 'lw',   [np.log(622. / 1008.)], .04),
    ('rho|T,p',      'eq', ['lp', 'l1/T'],           'lrho', [np.log(100 / 287.05) - .004], .01),
    ('P=VI',         'eq', ['lV', 'lI'],             'lP',   [0.], .01),
    ('S=VI',         'eq', ['lV', 'lI'],             'lS',   [0., S3, L3], .01),
    ('P=S.PF',       'eq', ['lS', 'lPF'],            'lP',   [0.], .01),
    ('S|P,Q',        'eq', ['PQ'],                   'lS',   [0.], .01),
    ('PF|P,Q',       'eq', ['P/PQ'],                 'lPF',  [0.], .01),
    ('P=VI.PF',      'eq', ['lV', 'lI', 'lPF'],      'lP',   [0., S3, L3], .02),
    ('PQ=VI',        'eq', ['lV', 'lI'],             'PQ',   [0., S3, L3], .02),
    ('P=tau.om',     'eq', ['ltau', 'lom'],          'lP',   [np.log(2 * np.pi / 60)], .01),
    ('P=C.flow.dT',  'eq', ['lflow', 'dT'],          'lP',   [np.log(c / 3600) for c in (4.13e6, 1.62e6, 1.21e3)], .03),
    ('P=dE/dt',      'eq', ['lP'],                   'dE',   [0.], .03),
    ('Td<T',         'le', ['esT'],                  'esTd', [0.], .02),
    ('P<S',          'le', ['lS'],                   'lP',   [0.], .02),
    ('P<VI',         'le', ['lV', 'lI'],             'lP',   [0., S3, L3], .02),
    ('Q<S',          'le', ['lS'],                   'lQ',   [0.], .02),
]
LN = [l[0] for l in LAWS]; NLAW = len(LAWS); KIND = np.array([{'eq': 0, 'le': 1, 're': 2}[l[1]] for l in LAWS])
FAMILY = {**{k: 'humid air' for k in LN[:13]}, **{k: 'electric power' for k in LN[13:20]}, 'P=tau.om': 'rotation', 'P=C.flow.dT': 'heat flow', 'P=dE/dt': 'energy', 'Td<T': 'humid air', 'P<S': 'electric power', 'P<VI': 'electric power', 'Q<S': 'electric power', 'T~T': 'redundancy'}

def plausible(X):
    """hypothesis mask C x L from hard sensor ranges, and base-unit signals C x L x KT"""
    st = X.shape[1] // KT; Z = X[:, ::st][:, :KT]; B = (Z[:, None] - LB[None, :, None]) / LA[None, :, None]
    lo = np.array([SPEC[q][0] for q, _ in LAB]); hi = np.array([SPEC[q][1] for q, _ in LAB]); qa, qb = np.quantile(B, [.02, .98], axis=2)
    m = (qa >= lo) & (qb <= hi) & (B.min(2) > lo - .5 * (hi - lo)) & (B.max(2) < hi + .5 * (hi - lo))
    return m, B

class Atoms:
    def __init__(s, X, dt):
        s.C, s.dt = X.shape[0], dt; s.m, s.B = plausible(X); s.X = X; s.c = {}
    def base(s, q, f, act=False, sens=None, neutral=None):
        """single-channel atom list for quantity q, f maps the base signal to log domain; act keeps samples above 3 % of the peak.
        Z: the atom without the role of one owner channel, i.e. at the neutral element of the role where one exists (RH = 100 %, Q = 0, PF = 1, e = 0)
        and at twice the scale otherwise. E: sensitivity of the atom to the scale of each owner channel"""
        L, G, M, O, Z, E = [], [], [], [], [], []
        for l in np.where(LQ == QI[q])[0]:
            for c in np.where(s.m[:, l])[0]:
                b = s.B[c, l]; a = np.abs(b)
                if act:
                    mx = a.max()
                    if mx <= 0: continue
                    v = a > .03 * mx
                else: v = np.isfinite(b)
                y = f(b); v &= np.isfinite(y)
                if v.sum() < 16: continue
                L.append(np.where(v, y, 0)); G.append(np.sign(b)); M.append(v); O.append((c, -1, l, -1)); z = np.where(v, y, 0) + np.log(2.) if neutral is None else np.full(KT, float(neutral)); Z.append((z, z)); E.append((1. if sens is None else float(np.median(sens(b)[v])), 0.))
        return s.pack(L, G, M, O, Z, E)
    @staticmethod
    def pack(L, G, M, O, Z, E):
        if not L: return np.zeros((0, KT)), np.zeros((0, KT)), np.zeros((0, KT), bool), np.zeros((0, 4), np.int64), np.zeros((0, 2, KT)), np.zeros((0, 2))
        return np.array(L), np.array(G, float), np.array(M), np.array(O, np.int64), np.array(Z), np.array(E, float)
    def get(s, k):
        if k in s.c: return s.c[k]
        lg = lambda b: np.log(np.maximum(np.abs(b), 1e-12)); lp = lambda b: np.where(b > 0, np.log(np.maximum(b, 1e-12)), np.nan)
        es = lambda b: np.where((b > -90) & (b < 200), LOG_ES(np.clip(b, -90, 200)), np.nan)
        if k == 'esT': r = s.base('T', es)
        elif k == 'esTd': r = s.base('Td', es)
        elif k == 'ST': r = s.base('T', lambda b: b / 10)
        elif k == 'l1/T': r = s.base('T', lambda b: -np.log(np.maximum(b + 273.15, 1)))
        elif k == 'lRH': r = s.base('RH', lambda b: lp(b / 100), neutral=0.)
        elif k == 'l1RH': r = s.base('RH', lambda b: np.where(b < 97, np.log(np.maximum(1 - b / 100, 1e-3)), np.nan), sens=lambda b: b / np.maximum(100 - b, 1), neutral=0.)
        elif k == 'l1/p': r = s.base('p', lambda b: -lp(b))
        elif k in ('le', 'les', 'lp', 'lw', 'lrho'): r = s.base(k[1:], lp)
        elif k == 'lVPD': r = s.base('VPD', lambda b: np.where(b > .15, np.log(np.maximum(b, 1e-9)), np.nan))
        elif k in ('lP', 'lS', 'lQ', 'lV', 'lI', 'lPF', 'ltau', 'lom', 'lflow'): r = s.base(k[1:], lg, act=True, neutral=0. if k == 'lPF' else None)
        elif k == 'dE': r = s.energy()
        else: r = s.pair(k)
        s.c[k] = r; return r
    def energy(s):
        L, G, M, O, Z, E = [], [], [], [], [], []; X = s.X; n = X.shape[1]; k = n // KT * 4                      # mean power over sliding spans, a counter must not decrease
        for l in np.where(LQ == QI['E'])[0]:
            for c in range(s.C):
                b = X[c] / LA[l]; d = np.diff(b)
                if d.min() < 0 or b[-1] <= b[0]: continue
                t = np.arange(0, n, n // KT)[:KT]; a, e = np.clip(t - 8 * k // 4, 0, n - 1), np.clip(t + 8 * k // 4, 0, n - 1); p = (b[e] - b[a]) / ((e - a) * s.dt / 3600)
                v = p > 0
                if v.sum() < 16: continue
                L.append(np.where(v, np.log(np.maximum(p, 1e-12)), 0)); G.append(np.ones(KT)); M.append(v); O.append((c, -1, l, -1)); z = L[-1] + np.log(2.); Z.append((z, z)); E.append((1., 0.))
        return s.pack(L, G, M, O, Z, E)
    def pair(s, k):
        L, G, M, O, Z, E = [], [], [], [], [], []; lm = lambda v: np.log(np.maximum(v, 1e-9))
        qa, qb = {'PQ': ('P', 'Q'), 'P/PQ': ('P', 'Q'), 'dT': ('T', 'T'), 'es-e': ('es', 'e')}[k]
        ha = [(c, l) for l in np.where(LQ == QI[qa])[0] for c in np.where(s.m[:, l])[0]]; hb = [(c, l) for l in np.where(LQ == QI[qb])[0] for c in np.where(s.m[:, l])[0]]
        for c, l in ha:
            a = s.B[c, l]
            for d, m in hb:
                if c == d: continue
                b = s.B[d, m]
                if k == 'dT':
                    y = a - b; v = y > .3
                    if v.mean() < .2 or y.max() > 180: continue
                    v &= y > .03 * y.max(); g = np.ones(KT); z = (lm(2 * a - b), lm(np.abs(a - 2 * b)) if k == 'dT' else lm(a)); e = (np.median(np.abs(a[v]) / y[v]), np.median(np.abs(b[v]) / y[v])); y = lm(y)
                elif k == 'es-e':
                    y = a - b; v = y > .15
                    if v.mean() < .3 or (y < -.2).mean() > .02: continue
                    g = np.ones(KT); z = (lm(2 * a - b), lm(np.abs(a - 2 * b)) if k == 'dT' else lm(a)); e = (np.median(np.abs(a[v]) / y[v]), np.median(np.abs(b[v]) / y[v])); y = lm(y)
                else:
                    A, Bm = np.abs(a).max(), np.abs(b).max()
                    if A <= 0 or Bm <= 0 or not 1e-3 < Bm / A < 1e2: continue
                    h = np.hypot(a, b); v = h > .03 * h.max(); g = np.sign(a) if k == 'P/PQ' else np.ones(KT)
                    y = lm(h); z = (lm(np.hypot(2 * a, b)), lm(np.abs(a))); q2 = np.median((b[v] / h[v])**2); e = (1 - q2, q2)
                    if k == 'P/PQ': y = lm(np.abs(a)) - y; v &= np.abs(a) > .03 * A; z = (lm(2 * np.abs(a)) - z[0], np.zeros(KT)); e = (q2, q2)
                if v.sum() < 16: continue
                L.append(np.where(v, y, 0)); G.append(g); M.append(v); O.append((c, d, l, m)); Z.append(z); E.append(e)
        return s.pack(L, G, M, O, Z, E)

@nb.njit(cache=True)
def _mad(r):
    m = np.median(r); return m, 1.4826 * np.median(np.abs(r - m))

@nb.njit(cache=True)
def _scan(R1, G1, M1, O1, Z1, R2, G2, M2, O2, Z2, R3, G3, M3, O3, Z3, C, GC, MC, OC, ZC, const, kind, dmax, smax, cap):
    T = C.shape[1]; n_ = 0; idx = np.zeros((cap, 5), np.int64); F = np.zeros((cap, 16)); r = np.empty(T); a = np.empty(T); b = np.empty(T); full = False; step = T // 16
    for i in range(R1.shape[0]):
        for j in range(R2.shape[0]):
            if O2[j, 0] >= 0 and (O2[j, 0] == O1[i, 0] or O2[j, 0] == O1[i, 1] or (O2[j, 1] >= 0 and (O2[j, 1] == O1[i, 0] or O2[j, 1] == O1[i, 1]))): continue
            for k in range(R3.shape[0]):
                if O3[k, 0] >= 0 and (O3[k, 0] == O1[i, 0] or O3[k, 0] == O1[i, 1] or O3[k, 0] == O2[j, 0] or O3[k, 0] == O2[j, 1]): continue
                for c in range(C.shape[0]):
                    bad = False
                    for u in range(2):
                        o = OC[c, u]
                        if o < 0: continue
                        if o == O1[i, 0] or o == O1[i, 1] or o == O2[j, 0] or o == O2[j, 1] or o == O3[k, 0]: bad = True
                    if bad: continue
                    if kind == 2 and OC[c, 0] < O1[i, 0]: continue
                    s = 0.; n = 0
                    for t in range(step // 2, T, step):
                        if M1[i, t] and M2[j, t] and M3[k, t] and MC[c, t]: s += C[c, t] - R1[i, t] - R2[j, t] - R3[k, t]; n += 1
                    if n < 3: continue
                    s /= n; best = 0; bd = 1e9
                    for q in range(len(const)):
                        d = abs(s - const[q])
                        if d < bd: bd = d; best = q
                    if kind == 0 and bd > .6: continue
                    if kind == 1 and (s - const[best] > .4 or s - const[best] < -4): continue
                    if kind == 2 and bd > 1.: continue
                    n = 0; ag = 0
                    for t in range(T):
                        if M1[i, t] and M2[j, t] and M3[k, t] and MC[c, t]:
                            a[n] = C[c, t]; b[n] = R1[i, t] + R2[j, t] + R3[k, t] + const[best]; r[n] = a[n] - b[n]
                            if G1[i, t] * G2[j, t] * G3[k, t] * GC[c, t] >= 0: ag += 1
                            n += 1
                    if n < 16: continue
                    d, sg = _mad(r[:n])
                    if kind == 0 and (abs(d) > dmax or sg > smax): continue
                    viol = 0
                    for t in range(n):
                        if r[t] > .03: viol += 1
                    q95 = np.sort(r[:n])[int(.95 * (n - 1))]
                    if kind == 1 and (viol > .08 * n or d < -2.5): continue
                    if kind == 2 and (abs(d) > 1. or sg > .6): continue
                    va = _mad(a[:n])[1]; ma, mb = a[:n].mean(), b[:n].mean(); ca = np.sqrt(((a[:n] - ma)**2).mean()); cb = np.sqrt(((b[:n] - mb)**2).mean()); co = ((a[:n] - ma) * (b[:n] - mb)).mean() / (ca * cb + 1e-9)
                    if kind == 2 and co < .3: continue
                    if n_ >= cap: full = True; break
                    idx[n_, 0] = i; idx[n_, 1] = j; idx[n_, 2] = k; idx[n_, 3] = c; idx[n_, 4] = best
                    F[n_, 0] = d; F[n_, 1] = sg; F[n_, 2] = va; F[n_, 3] = co; F[n_, 4] = n / T; F[n_, 5] = ag / n; F[n_, 6] = viol / n; F[n_, 7] = q95 - d
                    # misfit |median| + spread of the residual when the role of one channel is removed
                    for u in range(4):
                        for h in range(2):
                            ow = O1[i, h] if u == 0 else O2[j, h] if u == 1 else O3[k, h] if u == 2 else OC[c, h]
                            if ow < 0: F[n_, 8 + 2 * u + h] = -1; continue
                            m = 0
                            for t in range(T):
                                if M1[i, t] and M2[j, t] and M3[k, t] and MC[c, t]:
                                    b[m] = r[m] + (R1[i, t] - Z1[i, h, t] if u == 0 else R2[j, t] - Z2[j, h, t] if u == 1 else R3[k, t] - Z3[k, h, t] if u == 2 else ZC[c, h, t] - C[c, t]); m += 1
                            q0, q1 = _mad(b[:m]); F[n_, 8 + 2 * u + h] = abs(q0) + q1
                    n_ += 1
                if full: break
            if full: break
        if full: break
    return idx[:n_], F[:n_]

DUM = (np.zeros((1, KT)), np.ones((1, KT)), np.ones((1, KT), np.bool_), -np.ones((1, 4), np.int64), np.zeros((1, 2, KT)), np.zeros((1, 2)))
NCF, NEF = 14, 5                              # features per check and per edge

def compile_checks(X, dt, laws=None, dmax=.25, smax=.25, top=32):
    """returns list of dict(law, m=[(channel, label), ...], f=check features, g=edge features)"""
    A = Atoms(X, dt); out = []
    for li, (name, kind, R, Cn, const, tol) in enumerate(LAWS):
        if laws is not None and name not in laws: continue
        ra = [A.get(k) for k in R]
        if any(len(r[0]) == 0 for r in ra): continue
        c = A.get(Cn)
        if len(c[0]) == 0: continue
        ra += [DUM] * (3 - len(ra)); idx, F = _scan(*ra[0][:5], *ra[1][:5], *ra[2][:5], *c[:5], np.array(const), int(KIND[li]), dmax, smax, 4000)
        if len(idx) == 0: continue
        sc = np.abs(F[:, 0]) + F[:, 1] if kind == 'eq' else (-F[:, 3]); o = np.argsort(sc)[:top]; n = len(idx)
        for q in o:
            f = F[q]; mem, eg = [], []; sg = max(f[1], 2e-3)
            for u, (at, ix) in enumerate(zip((ra[0], ra[1], ra[2], c), idx[q][:4])):
                ow = at[3][ix]
                if ow[0] < 0: continue
                for h in (0, 1):
                    if ow[h] >= 0: fz = f[8 + 2 * u + h]; mem.append((int(ow[h]), int(ow[2 + h]))); eg.append([np.log((fz + .01) / (abs(f[0]) + f[1] + .01)), np.log(fz + .01), np.log(np.clip(at[4 + 1][ix, h], 1e-3, 20)), float(ow[1] >= 0), float(u == 3)])
            d = abs(f[0]); lv = [e[0] for e in eg]
            cf = [min(d / tol, 12) / 4, np.log(max(d, 1e-3)), np.log(sg), np.log(max(f[2], 2e-3)), np.log(sg / max(f[2], 2e-3)), f[3], f[4], f[5], f[6] * 5, min(abs(f[7]), 2), min(lv), np.log1p(n), float(KIND[li] == 1), float(KIND[li] == 2)]
            out.append(dict(law=li, m=mem, f=np.array(cf, np.float32), g=np.array(eg, np.float32), d=float(f[0]), s=float(f[1])))
    return out
