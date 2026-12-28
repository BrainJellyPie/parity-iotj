"""Algebra of unit errors. A labelled system with true law instances is a code word; a unit error is silent when every law residual stays zero.
All tests are done at generic points that satisfy a law exactly, so they depend on the laws and units alone and not on the recorded data."""
import numpy as np, itertools
from units import *; import laws
ES = laws.LOG_ES; IES = lambda y: (lambda g: 243.12 * g / (17.62 - g))(y - np.log(6.112)); lg = lambda v: np.log(np.abs(v) + 1e-300)
C = {l[0]: l[4] for l in laws.LAWS}
# member order follows compile_checks: right-hand owners first, left-hand owner last. solve(v) returns the last member from the others, res(v) the log residual before the constant
R = {
 'Td|T,RH': (lambda v: IES(ES(v[0]) + lg(v[1] / 100)), lambda v: ES(v[2]) - ES(v[0]) - lg(v[1] / 100), 'T RH Td'), 'e|T,RH': (lambda v: np.exp(ES(v[0])) * v[1] / 100, lambda v: lg(v[2]) - ES(v[0]) - lg(v[1] / 100), 'T RH e'),
 'e|Td': (lambda v: np.exp(ES(v[0])), lambda v: lg(v[1]) - ES(v[0]), 'Td e'), 'es|T': (lambda v: np.exp(ES(v[0])), lambda v: lg(v[1]) - ES(v[0]), 'T es'),
 'VPD|T,RH': (lambda v: np.exp(ES(v[0])) * (1 - v[1] / 100), lambda v: lg(v[2]) - ES(v[0]) - lg(1 - v[1] / 100), 'T RH VPD'), 'VPD|es,RH': (lambda v: v[0] * (1 - v[1] / 100), lambda v: lg(v[2]) - lg(v[0]) - lg(1 - v[1] / 100), 'es RH VPD'),
 'e|es,RH': (lambda v: v[0] * v[1] / 100, lambda v: lg(v[2]) - lg(v[0]) - lg(v[1] / 100), 'es RH e'), 'VPD|es,e': (lambda v: v[0] - v[1], lambda v: lg(v[2]) - lg(v[0] - v[1]), 'es e VPD'),
 'w|e,p': (lambda v: np.exp(C['w|e,p'][0]) * v[0] / v[1], lambda v: lg(v[2]) - lg(v[0]) + lg(v[1]), 'e p w'), 'w|Td,p': (lambda v: np.exp(C['w|Td,p'][0] + ES(v[0])) / v[1], lambda v: lg(v[2]) - ES(v[0]) + lg(v[1]), 'Td p w'),
 'w|T,RH': (lambda v: np.exp(C['w|T,RH'][0] + ES(v[0])) * v[1] / 100, lambda v: lg(v[2]) - ES(v[0]) - lg(v[1] / 100), 'T RH w'), 'w|Td': (lambda v: np.exp(C['w|Td'][0] + ES(v[0])), lambda v: lg(v[1]) - ES(v[0]), 'Td w'),
 'rho|T,p': (lambda v: np.exp(C['rho|T,p'][0]) * v[0] / (v[1] + 273.15), lambda v: lg(v[2]) - lg(v[0]) + lg(v[1] + 273.15), 'p T rho'),
 'P=VI': (lambda v: v[0] * v[1], lambda v: lg(v[2]) - lg(v[0]) - lg(v[1]), 'V I P'), 'S=VI': (lambda v: v[0] * v[1], lambda v: lg(v[2]) - lg(v[0]) - lg(v[1]), 'V I S'), 'P=S.PF': (lambda v: v[0] * v[1], lambda v: lg(v[2]) - lg(v[0]) - lg(v[1]), 'S PF P'),
 'S|P,Q': (lambda v: np.hypot(v[0], v[1]), lambda v: lg(v[2]) - lg(np.hypot(v[0], v[1])), 'P Q S'), 'PF|P,Q': (lambda v: v[0] / np.hypot(v[0], v[1]), lambda v: lg(v[2]) - lg(v[0]) + lg(np.hypot(v[0], v[1])), 'P Q PF'),
 'P=VI.PF': (lambda v: v[0] * v[1] * v[2], lambda v: lg(v[3]) - lg(v[0]) - lg(v[1]) - lg(v[2]), 'V I PF P'), 'PQ=VI': (lambda v: np.sqrt(np.maximum((v[0] * v[1])**2 - v[2]**2, 0)), lambda v: lg(np.hypot(v[2], v[3])) - lg(v[0]) - lg(v[1]), 'V I P Q'),
 'P=tau.om': (lambda v: v[0] * v[1] * 2 * np.pi / 60, lambda v: lg(v[2]) - lg(v[0]) - lg(v[1]), 'tau om P'), 'P=C.flow.dT': (lambda v: np.exp(C['P=C.flow.dT'][0]) * v[0] * (v[1] - v[2]), lambda v: lg(v[3]) - lg(v[0]) - lg(v[1] - v[2]), 'flow T T P'), 'P=dE/dt': (lambda v: v[0], lambda v: lg(v[1]) - lg(v[0]), 'P E')}
DRAW = {'T': (12, 32), 'Td': (2, 11), 'RH': (30, 85), 'e': (6, 14), 'es': (16, 40), 'p': (980, 1020), 'V': (100, 400), 'I': (2, 50), 'S': (500, 5000), 'PF': (.6, .95), 'P': (400, 900), 'Q': (200, 700), 'tau': (5, 90), 'om': (500, 3000), 'flow': (2, 30)}
def generic(name, rng):
    solve, _, roles = R[name]; q = roles.split(); v = [rng.uniform(*DRAW[k]) for k in q[:-1]]
    if name == 'P=C.flow.dT': v[1] = v[2] + rng.uniform(4, 15)
    if name == 'PQ=VI': v[2] = v[0] * v[1] * rng.uniform(.6, .9)
    return np.array(v + [solve(v)])
def shift(name, v, y, l):
    """residual (after the best allowed constant) when values v, recorded in units y, are read under labels l"""
    b = [float(to_base(b_, to_unit(a, x))) for a, b_, x in zip(y, l, v)]
    with np.errstate(all='ignore'): r = R[name][1](b)
    return np.inf if not np.isfinite(r) else min(abs(r - c) for c in C[name])
class Code:
    """law instances that hold under the true labels of one window"""
    def __init__(s, ck, y, seed=0, tol=1e-6):
        s.y = np.asarray(y); u = {}
        for c in ck:
            if laws.KIND[c['law']] == 0 and all(s.y[i] == l for i, l in c['m']): u[(c['law'], tuple(i for i, _ in c['m']))] = 1
        s.inst = list(u); s.tol = tol; r = np.random.default_rng(seed); s.v = [[generic(laws.LN[k], r) for _ in range(2)] for k, _ in s.inst]; s.cover = sorted({i for _, m in s.inst for i in m})
        s.by = {i: [j for j, (_, m) in enumerate(s.inst) if i in m] for i in s.cover}
    def zero(s, lab, which=None):
        """are all law residuals zero when the window is read under lab"""
        for j in (range(len(s.inst)) if which is None else which):
            k, m = s.inst[j]; y, l = [s.y[i] for i in m], [lab[i] for i in m]
            if any(shift(laws.LN[k], v, y, l) > s.tol for v in s.v[j]): return False
        return True
    def category(s, claim, ch):
        """0 not covered by a law, 1 silent, 2 detectable but another single repair also fits, 3 uniquely correctable"""
        if ch not in s.by: return 0
        if s.zero(claim, s.by[ch]): return 1
        n = 0
        for c in s.cover:
            for l in np.where(LQ == LQ[claim[c]])[0]:
                if l == claim[c]: continue
                z = np.array(claim); z[c] = l; n += s.zero(z)
        return 3 if n == 1 else 2
    def units(s, i): return [l for l in np.where(LQ == LQ[s.y[i]])[0] if l != s.y[i]]
    def distance(s, tmax=4):
        """smallest number of simultaneous unit errors on covered channels that no law notices"""
        ch = [i for i in s.cover if s.units(i)]
        for t in range(1, tmax + 1):
            for cs in itertools.combinations(ch, t):
                for ls in itertools.product(*[s.units(i) for i in cs]):
                    z = s.y.copy(); z[list(cs)] = ls
                    if s.zero(z, sorted({j for i in cs for j in s.by[i]})): return t
        return tmax + 1
