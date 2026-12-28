"""PARITY model. (1) unit-equivariant channel scorer, (2) law-agnostic reliability network, (3) unrolled sum-product decoder."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
from units import *
from build import NINV, NCAN
from laws import NCF, NEF, KIND
torch.set_num_threads(int(__import__('os').environ.get('PARITY_THREADS', '2')))
LQt = torch.tensor(LQ)
_s = np.array([SPEC[q] for q in QTY]); SPD = torch.tensor(np.column_stack([np.log10(np.maximum(np.abs(_s[:, 2]), 1e-2)) / 4, np.log10(np.abs(_s[:, 3])) / 4, (_s[:, 0] < 0).astype(float), (_s[:, 1] < 300).astype(float)]), dtype=torch.float32)

# ------------------------------------------------------------------ (1) channel scorer, neural variant (the paper uses the trees below)
class Scorer(nn.Module):
    """energy s(q, T_u^-1 x): one network scores every hypothesis, so a unit change only permutes the labels"""
    def __init__(s, h=96, p=.1):
        super().__init__(); d = NINV + NCAN + NQ + 1 + 4
        s.f = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, h), nn.SiLU(), nn.Dropout(p), nn.Linear(h, 1))
        s.register_buffer('mu', torch.zeros(NINV + NCAN)); s.register_buffer('sd', torch.ones(NINV + NCAN)); s.register_buffer('seen', torch.ones(NQ, dtype=torch.bool))
    def forward(s, inv, can, ok, hide=None, use=None):
        """inv N x a, can N x L x b, ok N x L; hide: quantities scored from their specification alone; use: quantities allowed"""
        N = len(inv); hide = ~s.seen if hide is None else hide; n, l = torch.where(ok if use is None else ok & use[LQt][None])
        z = (torch.cat([inv[n], can[n, l]], 1) - s.mu) / s.sd; q = LQt[l]; tok = torch.where(hide[q], torch.full_like(q, NQ), q)
        e = s.f(torch.cat([z, Fn.one_hot(tok, NQ + 1).float(), SPD[q]], 1)).squeeze(1)
        return torch.full((N, NL), -30.).index_put((n, l), e)

def stack(D, systems):
    inv = np.concatenate([d['inv'] for s in systems for d in D[s]]); can = np.concatenate([d['can'] for s in systems for d in D[s]]); ok = np.concatenate([d['ok'] for s in systems for d in D[s]]); y = np.concatenate([d['y'] for s in systems for d in D[s]])
    w = np.concatenate([np.full(len(d['y']), 1. / sum(len(e['y']) for e in D[s])) for s in systems for d in D[s]])
    return [torch.tensor(np.nan_to_num(inv)), torch.tensor(np.nan_to_num(can)), torch.tensor(ok), torch.tensor(y), torch.tensor(w / w.mean(), dtype=torch.float32)]

def fit_scorer(D, systems, seed=0, epochs=14, bs=256, lr=2e-3, wd=1e-3, qdrop=.15, h=96, equivariant=True, noise=.05):
    torch.manual_seed(seed); inv, can, ok, y, w = stack(D, systems); ok = ok.clone(); ok[torch.arange(len(y)), y] = True
    m = Scorer(h); seen = torch.zeros(NQ, dtype=torch.bool); seen[LQt[y]] = True; m.seen = seen
    n, l = torch.where(ok); z = torch.cat([inv[n], can[n, l]], 1); m.mu, m.sd = z.mean(0), z.std(0) + 1e-3
    # balance quantities inside a system so that frequent ones do not dominate
    cnt = torch.bincount(LQt[y], minlength=NQ).float(); w = w * (cnt.mean() / cnt[LQt[y]]).clamp(.3, 3.); w = w / w.mean()
    o = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd); T = epochs * (len(y) // bs + 1); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=T); m.train()
    for _ in range(epochs):
        for b in torch.randperm(len(y)).split(bs):
            hide = ~seen | (torch.rand(NQ) < qdrop); iv = inv[b] + noise * m.sd[:NINV] * torch.randn(len(b), NINV); cn = can[b] + noise * m.sd[NINV:] * torch.randn(len(b), 1, NCAN)
            u = m(iv, cn, ok[b], hide=hide, use=seen); loss = (Fn.cross_entropy(u, y[b], reduction='none', label_smoothing=.0) * w[b]).mean()
            o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.); o.step(); sch.step()
    return m.eval()

def score(m, D, s):
    inv, can, ok, _, _ = stack(D, [s])
    with torch.no_grad(): u = torch.cat([m(inv[i:i + 1000], can[i:i + 1000], ok[i:i + 1000]) for i in range(0, len(inv), 1000)])
    return u.numpy(), (~m.seen)[LQt].numpy()

# unit-equivariant scorer with randomized trees: a row is one hypothesis (channel, label), the features depend on x only through T_u^-1 x
from sklearn.ensemble import ExtraTreesClassifier
def _rows(inv, can, n, l): return np.concatenate([inv[n], can[n, l], np.eye(NQ, dtype=np.float32)[LQ[l]]], 1).astype(np.float32)

def fit_trees(D, systems, seed=0, trees=150, leaf=5, neg=8):
    inv, can, ok, y, w = [t.numpy() for t in stack(D, systems)]; ok = ok.copy(); ok[np.arange(len(y)), y] = True; have = np.isin(np.arange(NQ), LQ[y]); ok &= have[LQ][None]
    r = np.random.default_rng(seed); n, l = np.where(ok); t = l == y[n]; k = t | (r.random(len(n)) < neg / np.maximum(ok.sum(1)[n] - 1, 1)); n, l, t = n[k], l[k], t[k]
    m = ExtraTreesClassifier(trees, min_samples_leaf=leaf, n_jobs=2, random_state=seed).fit(_rows(inv, can, n, l), t, sample_weight=w[n]); m.have = have; return m

def score_trees(m, D, s):
    inv, can, ok, _, _ = [t.numpy() for t in stack(D, [s])]; n, l = np.where(ok); p = m.predict_proba(_rows(inv, can, n, l))[:, 1]; U = np.full(ok.shape, -30.); U[n, l] = np.log(p + 1e-3) - np.log(1 - p + 1e-3)
    return U, ~m.have[LQ]

def fit_raw(D, systems, seed=0, trees=300):
    """the same trees on received values, one multi-class label per channel (no unit equivariance)"""
    X = np.concatenate([d['raw'] for s in systems for d in D[s]]); y = np.concatenate([d['y'] for s in systems for d in D[s]]); m = ExtraTreesClassifier(trees, min_samples_leaf=3, n_jobs=2, random_state=seed).fit(X, y); m.have = np.isin(np.arange(NQ), LQ[y]); return m
def score_raw(m, D, s):
    p = np.full((sum(len(d['y']) for d in D[s]), NL), 1e-4); p[:, m.classes_] = np.maximum(m.predict_proba(np.concatenate([d['raw'] for d in D[s]])), 1e-4); return np.log(p), ~m.have[LQ]

# ------------------------------------------------------------------ (2) + (3) decoder
class Graph:
    """disjoint union of Tanner graphs"""
    def __init__(g, samples, U, unseen, law_mask=None, kinds=(0, 1, 2)):
        ec, el, ek, cf, ef, lw = [], [], [], [], [], []; n = k = 0; y = []; sid = []
        for i, d in enumerate(samples):
            for c in d['ck']:
                if (law_mask is not None and c['law'] not in law_mask) or KIND[c['law']] not in kinds: continue
                for (v, l), e in zip(c['m'], c['g']): ec.append(n + v); el.append(l); ek.append(k); ef.append(e)
                cf.append(c['f']); lw.append(c['law']); k += 1
            n += len(d['y']); y.append(d['y']); sid += [i] * len(d['y'])
        g.n, g.k = n, k; T = lambda a, t=torch.long: torch.tensor(np.array(a), dtype=t)
        g.ec, g.el, g.ek = T(ec), T(el), T(ek); g.cf = T(np.array(cf).reshape(-1, NCF), torch.float32); g.ef = T(np.array(ef).reshape(-1, NEF), torch.float32); g.law = T(lw)
        g.U = T(U, torch.float32); g.un = T(unseen, torch.float32); g.y = T(np.concatenate(y)); g.sid = T(sid)

class Reliability(nn.Module):
    """maps check evidence to a log-likelihood weight per edge. Laws are not identified, so a law unseen in training is usable."""
    def __init__(s, h=32, iters=6, damp=.3, edge=False, learned=True, gate=True, cap=20.):
        super().__init__(); s.edge, s.iters, s.damp, s.learned, s.gate, s.cap = edge, iters, damp, learned, gate, cap
        s.c = nn.Sequential(nn.Linear(NCF, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU()); s.e = nn.Sequential(nn.Linear(h + (NEF if edge else 0), h), nn.SiLU(), nn.Linear(h, 1))
        s.la = nn.Parameter(torch.zeros(1)); s.bu = nn.Parameter(torch.tensor(-1.)); s.beta = nn.Parameter(torch.tensor(1.8)); s.register_buffer('mu', torch.zeros(NCF)); s.register_buffer('sd', torch.ones(NCF))
        nn.init.constant_(s.e[-1].bias, -2.)
    @staticmethod
    def testability(g):
        """T = 1 - misfit / misfit without the channel's role. A check is silent about a channel that it does not need"""
        return (1 - torch.exp(-g.ef[:, 0])).clamp(0, 1)
    def weights(s, g):
        w = s._weights(g); return w * s.testability(g) if s.gate else w
    def _weights(s, g):
        if not s.learned: r = g.cf[:, 0] * 4; w = torch.exp(s.beta) * torch.exp(-.5 * (r / 2)**2) * (g.cf[:, 12] == 0) * (g.cf[:, 13] == 0); return w[g.ek]
        h = s.c((g.cf - s.mu) / s.sd)[g.ek]; return s.cap * torch.sigmoid(s.e(torch.cat([h, g.ef], 1) if s.edge else h).squeeze(1) - np.log(s.cap / 4))
    def forward(s, g, all=False, iters=None):
        U = g.U * torch.exp(s.la) + s.bu * g.un
        if g.k == 0: return [U] if all else U
        w = s.weights(g); m = torch.zeros(len(w)); out = []; ew = torch.expm1(w)
        for _ in range(iters or s.iters):
            B = U.index_put((g.ec, g.el), m, accumulate=True); p = torch.exp(B[g.ec, g.el] - torch.logsumexp(B, 1)[g.ec]).clamp(1e-6, 1 - 1e-6)
            lp = Fn.logsigmoid(torch.log(p) - torch.log1p(-p) - m); t = torch.zeros(g.k).index_add(0, g.ek, lp)
            m = s.damp * m + (1 - s.damp) * torch.log1p(torch.exp(t[g.ek] - lp) * ew); out.append(B)
        out.append(U.index_put((g.ec, g.el), m, accumulate=True)); return out if all else out[-1]

def make_graphs(D, systems, US, UN, bs=48, seed=0, **kw):
    """US[s]: unary logits of system s, UN[s]: unseen-label indicator. Batches mix systems."""
    r = np.random.default_rng(seed); items = []
    for s in systems:
        i = 0
        for d in D[s]: items.append((s, d, US[s][i:i + len(d['y'])], UN[s])); i += len(d['y'])
    p = r.permutation(len(items)); G = []
    for b in range(0, len(p), bs): it = [items[k] for k in p[b:b + bs]]; G.append(Graph([d for _, d, _, _ in it], np.concatenate([u for _, _, u, _ in it]), np.concatenate([np.repeat(n[None], len(u), 0) for _, _, u, n in it]), **kw))
    return G

def fit_reliability(D, systems, US, UN, seed=0, epochs=8, lr=4e-3, wd=1e-3, gkw={}, **kw):
    torch.manual_seed(seed); G = make_graphs(D, systems, US, UN, seed=seed, **gkw); m = Reliability(**kw); cf = torch.cat([g.cf for g in G]); m.mu, m.sd = cf.mean(0), cf.std(0) + 1e-3
    o = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd); sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=epochs * len(G)); m.train()
    for _ in range(epochs):
        for i in torch.randperm(len(G)).tolist():
            g = G[i]; keep = g.U[torch.arange(g.n), g.y] > -29; B = m(g, all=True); loss = sum(Fn.cross_entropy(b[keep], g.y[keep]) for b in B[1:]) / max(len(B) - 1, 1) if len(B) > 1 else Fn.cross_entropy(B[0][keep], g.y[keep])
            o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.); o.step(); sch.step()
    return m.eval()

def decode(m, D, s, U, un, bs=50, **kw):
    out = []; i = 0
    with torch.no_grad():
        for b in range(0, len(D[s]), bs):
            it = D[s][b:b + bs]; n = sum(len(d['y']) for d in it); out.append(m(Graph(it, U[i:i + n], np.repeat(un[None], n, 0), **kw)).numpy()); i += n
    return np.concatenate(out)
