"""Number of message rounds and damping on the nine design systems -> out/r2_devrounds.pkl. Run after dev2.py. usage: dev_rounds.py"""
import os, pickle, numpy as np, warnings; warnings.filterwarnings('ignore')
from units import *; import data, build, cv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', ''); o = {}
for sd in (0, 1):
    D = build.bank(sd); D = {s: D[s] for s in data.DEV}; F = cv.DEVF; fi, inn = pickle.load(open(build.CACHE + f'dev_et_{sd}.pkl', 'rb'))
    for it, damp in ((1, .3), (1, 0.), (2, .3), (3, .3), (6, .3)):
        b, _ = cv.decoder_cv(D, F, fi, inn, sd, gkw=dict(kinds=(0,)), iters=it, damp=damp); a = cv.acc(D, b); o[(sd, it, damp)] = {s: float(v['joint']) for s, v in a.items()}; print(sd, 'rounds', it, 'damping', damp, round(100 * np.mean(list(o[(sd, it, damp)].values())), 1), flush=True)
pickle.dump(o, open(OUT + 'r2_devrounds.pkl', 'wb'))
