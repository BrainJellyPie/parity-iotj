"""Different uses of the same matches, and processing time. usage: exp_r1.py mech|time SEED"""
import sys, os, time, pickle, zipfile, glob, numpy as np, torch, pandas as pd, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv, laws, model as M, external as X, baselines as Z
from data import F as num, DATA
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); EQ = X.EQ; mode, sd = sys.argv[1], int(sys.argv[2]); t0 = time.time(); F = cv.FOLDS; W = data.W; KW = dict(kinds=(0,)); XS = list(X.load())
L26 = [s for s in data.SYSTEMS if s not in data.NOLAW + ['Beijing']] + ['Macapa Station', 'Rome Network', 'Namib Coast', 'Beech Forest', 'Jaw Crusher', 'Ventilation Meter']
yv = lambda D, s: np.concatenate([d['y'] for d in D[s]])
def ready():
    D = build.bank(sd); E = X.bank(sd); fi, inn = pickle.load(open(build.CACHE + f'scorer_{sd}.pkl', 'rb')); MS = pickle.load(open(build.CACHE + f'decoder_{sd}.pkl', 'rb')); fs, fr = X.models(sd)
    U = {s: fi[g][s] for g, f in enumerate(F) for s in f}; NET = {s: MS[g] for g, f in enumerate(F) for s in f}; U.update({s: M.score_trees(fs, E, s) for s in E}); NET.update({s: fr for s in E}); return D, E, U, NET, inn, MS, fr
def soft(b): p = np.exp(b - b.max(1, keepdims=True)); return p / p.sum(1, keepdims=True)
def save(o): pickle.dump(o, open(OUT + f'r1_{mode}_{sd}.pkl', 'wb'))
def claim_decode(m, T, U, un, E, bs=50):
    o = []; i = 0
    with torch.no_grad():
        for b in range(0, len(T), bs): it = T[b:b + bs]; n = sum(len(d['y']) for d in it); o.append(m(M.Graph(it, U[i:i + n] + E[i:i + n] / float(torch.exp(m.la)), np.repeat(un[None], n, 0), kinds=(0,))).numpy()); i += n
    return np.concatenate(o)
class Votes(M.Reliability):
    """every match adds its weight to the labels that it requires, whatever the other channels of the match say"""
    def forward(s, g, all=False, iters=None):
        U = g.U * torch.exp(s.la) + s.bu * g.un
        if g.k == 0: return [U] if all else U
        B = U.index_put((g.ec, g.el), s.weights(g), accumulate=True); return [U, B] if all else B
if mode == 'mech':
    D, E, U, NET, inn, MS, fr = ready(); A = {**D, **E}; R = {}
    def rec(n, s, b): R.setdefault(n, {})[s] = dict(y=yv(A, s), p=np.asarray(b).argmax(1), c=soft(np.asarray(b, float)).max(1))
    def fitnet(cls, tr, US, UN, **kw):
        old = M.Reliability; M.Reliability = cls; m = M.fit_reliability(D, tr, US, UN, seed=sd, gkw=KW, edge=False, **kw); M.Reliability = old; return m
    def lawfeat(DD, sy, net):
        """for every channel and label the largest and the summed learned weight of the matches that require it"""
        o = []
        with torch.no_grad():
            for s in sy:
                w = DD[s]; n = sum(len(d['y']) for d in w); g = M.Graph(w, np.zeros((n, NL)), np.zeros((n, NL)), kinds=(0,)); a = np.zeros((n, NL)); b = np.zeros((n, NL))
                if g.k: e = net.weights(g).numpy(); np.maximum.at(a, (g.ec.numpy(), g.el.numpy()), e); np.add.at(b, (g.ec.numpy(), g.el.numpy()), e)
                o.append(np.concatenate([a, b], 1))
        return np.concatenate(o)
    for g in range(len(F) + 1):
        ext = g == len(F); te = XS if ext else F[g]; tr = data.SYSTEMS if ext else list(inn[g]); US = {s: (U[s] if ext else inn[g][s])[0] for s in tr}; UN = {s: (U[s] if ext else inn[g][s])[1] for s in tr}; net = fr if ext else MS[g]
        vo = fitnet(Votes, tr, US, UN); one = fitnet(M.Reliability, tr, US, UN, iters=1)
        fx = lambda DD, sy: np.concatenate([Z.cat(DD, sy, 'raw'), lawfeat(DD, sy, net)], 1); Y = Z.cat(D, tr, 'y'); FX = fx(D, tr); gb = Z._l(sd).fit(FX, Y); et = Z.ExtraTreesClassifier(300, min_samples_leaf=3, n_jobs=1, random_state=sd).fit(FX, Y)
        for s in te:
            rec('Votes', s, M.decode(vo, A, s, *U[s], **KW)); rec('One round', s, M.decode(one, A, s, *U[s], **KW)); rec('PARITY', s, M.decode(net, A, s, *U[s], **KW)); q = fx(A, [s]); rec('LightGBM + learned weights', s, Z.full(gb.predict_proba(q), gb.classes_)); rec('ExtraTrees + learned weights', s, Z.full(et.predict_proba(q), et.classes_))
        save(R); print(sd, g, round(time.time() - t0), {n: round(np.mean([(v['p'] == v['y']).mean() for v in r.values()]), 3) for n, r in R.items()}, flush=True)
elif mode == 'time':
    os.environ['OMP_NUM_THREADS'] = '1'; S = data.load(); rng = np.random.default_rng(0); net = pickle.load(open(build.CACHE + 'decoder_0.pkl', 'rb'))[0]; laws.compile_checks(data.draw(S['Jena'], rng)['X'], 1800, laws=EQ); R = {}
    for C in (8, 16, 32, 64, 128):
        a = []
        for _ in range(12):
            x, y = [], []
            while len(y) < C: d = data.draw(S[data.SYSTEMS[rng.integers(28)]], rng); x += list(d['X']); y += list(d['y'])
            x, y = np.array(x[:C]), np.array(y[:C]); t = time.perf_counter(); [build.inv_features(v, 600.) for v in x]; [build.can_features(v) for v in x]; ck = laws.compile_checks(x, 600., laws=EQ); g = M.Graph([dict(ck=ck, y=y)], rng.normal(-4, 1.5, (C, NL)), np.zeros((C, NL)))
            with torch.no_grad(): net(g)
            a.append(time.perf_counter() - t)
        R[C] = a; print(C, round(float(np.median(a)), 3), 's', round(float(np.max(a)), 3), flush=True); save(R)
print('done', round(time.time() - t0))
