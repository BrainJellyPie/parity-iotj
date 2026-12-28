"""Figures 2 to 8. Every plotted value comes from fig_data.json. usage: python make_figures.py [2 3 ...]"""
import sys; from figstyle import *; from matplotlib.legend_handler import HandlerTuple; import matplotlib.patheffects as pe
MK = {'air': 'o', 'power': 's', 'machine': '^'}; DC = {'air': SAGE, 'power': BLUE, 'machine': OCHRE}; DT = {'air': 'air', 'power': 'power', 'machine': 'heat'}
dash = lambda *a: (0, a); SOLID = '-'

def fig2():
    D = DATA['fig2']; H = 146; g = Fig(H); y0, h = 37, 92; FC = {'humid air': SAGE, 'electric power': BLUE, 'heat flow': BRICK, 'rotation': OCHRE}; FM = {'humid air': 'o', 'electric power': 's', 'heat flow': '^', 'rotation': 'v'}
    ax = g.ax(36, y0, 146, h); rng = np.random.default_rng(1); fs = list(FC); ax.axhspan(.95, 1.05, color=mix(SAGE, .84), lw=0, zorder=0); ax.axhline(1, color=mix(INK, .3), lw=.7, zorder=1)
    for f, v in D['rows']: ax.plot(fs.index(f) + rng.uniform(-.33, .33), v, FM[f], ms=4, mfc=mix(FC[f], .5), mec=FC[f], mew=.6, zorder=3)
    ax.set_ylim(.92, 1.08); ax.set_xlim(-.5, 3.5); ax.set_xticks(range(4)); ax.set_xticklabels(['humid\nair', 'electric\npower', 'heat\nflow', 'rotation'], linespacing=.95); ax.tick_params(axis='x', length=0, pad=3); ax.set_yticks([.95, 1, 1.05]); ax.set_yticklabels(['0.95', '1.00', '1.05']); ax.set_ylabel('Left / right side', labelpad=1); g.head(2, 36, 'a', 'Law instances')
    ax = g.ax(258, y0, 92, h); N = {'PF|P,Q': 'power factor', 'P=tau.om': 'P = τω', 'e|es,RH': 'e = e$_s$ RH', 'S=VI': 'S = κVI', 'Td|T,RH': 'dew point', 'P=C.flow.dT': 'heat flow', 'PQ=VI': '√(P²+Q²) = κVI', 'P=VI': 'P = VI', 'w|T,RH': 'mixing ratio'}; gx = np.linspace(-4, 0, 220); R = D['ridges']; n = len(R)
    for i, (k, f, a, b) in enumerate(R):
        y = n - 1 - i; c = FC[f]; a, b = np.array(a), np.array(b); ax.fill_between(gx, y, y + .84 * b, color=mix(SLATE, .82), lw=0, zorder=20 - y); ax.plot(gx, y + .84 * b, color=SLATE, lw=.8, ls=dash(2.2, 1.2), zorder=20.1 - y)
        ax.fill_between(gx, y, y + .84 * a, color=mix(c, .55), lw=0, zorder=20.2 - y); ax.plot(gx, y + .84 * a, color=c, lw=1.1, zorder=20.3 - y)
    ax.set_yticks(np.arange(n) + .3); ax.set_yticklabels([N[r[0]] for r in R[::-1]]); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); ax.set_ylim(-.05, n); ax.set_xlim(-4, 0); ax.set_xticks([-4, -2, 0]); ax.set_xticklabels(['10$^{-4}$', '10$^{-2}$', '10$^{0}$']); ax.set_xlabel('Misfit |δ| + σ'); g.head(196, 211, 'b', 'Correct vs. coincidental matches')
    ax = g.ax(386, y0, 124, h); B = DATA['new2']; MM = [('PARITY', BRICK, None), ('Pairs + learned weights', SAGE, '////'), ('Law matching', OCHRE, None), ('Scorer', PLUM, '....')]
    for i, (t, v, _) in enumerate(B):
        for j, (m, c, ht) in enumerate(MM):
            q = 100 * v[m]; bar(ax, i + (j - 1.5) * .21, q, .19, c, ht)
            if m == 'PARITY': ax.text(i - 1.5 * .21 - .09, q + 2, f'{q:.1f}', ha='left', va='bottom', fontsize=8, color=BRICK)
    ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 104); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xticks(range(3)); ax.set_xticklabels([b[0] for b in B]); ax.tick_params(axis='x', length=0, pad=3); ax.set_xlabel('Misfit of the best law (%)'); g.head(362, 386, 'c', 'Accuracy (%)')
    g.f.legend([Rectangle((0, 0), 1, 1, fc=mix(c, .52), ec=mix(c, .15), lw=0, hatch=ht) for _, c, ht in MM], ['PARITY', 'pairwise classifier', 'greedy law assignment', 'single-channel model'], loc='center right', bbox_to_anchor=(1, 5.5 / H), ncols=4, handlelength=1.1, handleheight=.8, handletextpad=.3, columnspacing=1., borderpad=0, borderaxespad=0, fontsize=8)
    return g.save('fig2_physics')

NAME = {'LightGBM + laws': 'LightGBM with laws', 'ExtraTrees + laws': 'ExtraTrees with laws', 'Law matching': 'Greedy assignment', 'Pairs + learned weights': 'Pairwise classifier', 'Co-occurrence CRF': 'Co-occurrence CRF', 'SetTransformer': 'Set Transformer', 'RandomForest': 'Random forest', 'Scorer': 'single-channel model'}
def fig3():
    D = DATA['new3']; H = 164; g = Fig(H); A3 = DATA['new3a']; M = [m for m in ('PARITY', 'Pairs + learned weights', 'ExtraTrees + laws', 'LightGBM + laws', 'Law matching', 'Co-occurrence CRF', 'SetTransformer', 'Scorer') if m in A3][::-1]; n = len(M); y0, h = 39, 109; ax = g.ax(94, y0, 64, h)
    for r, m in enumerate(M):
        c = BRICK if m == 'PARITY' else SLATE; (a, b), (o, _) = [(np.array(v) * 100, 0) for v in A3[m]]; bar(ax, r + .19, a[0], .36, c, horizontal=True); bar(ax, r - .19, o[0], .36, mix(c, .45), '////', horizontal=True); ax.plot(a[1:], [r + .19] * 2, color=INK, lw=.7, zorder=6); ax.plot(o[1:], [r - .19] * 2, color=INK, lw=.7, zorder=6)
    ax.set_yticks(range(n)); ax.set_yticklabels([{'Law matching': 'Greedy law assignment', 'Scorer': 'Single-channel model'}.get(m, NAME.get(m, m)) for m in M], fontsize=8); [t.set_color(BRICK) or t.set_fontweight('semibold') for t, m in zip(ax.get_yticklabels(), M) if m == 'PARITY']; ax.tick_params(axis='y', length=0); ax.set_ylim(-.55, n - .45); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(['0', '', '50', '', '100']); ax.set_xlabel('Accuracy (%)'); g.head(2, 74, 'a', 'Held-out systems')
    g.f.legend([Rectangle((0, 0), 1, 1, fc=mix(SLATE, .52), lw=0), Rectangle((0, 0), 1, 1, fc=mix(mix(SLATE, .45), .52), ec=mix(SLATE, .4), lw=0, hatch='////')], ['covered by a law', 'other'], loc='center', bbox_to_anchor=(88 / W, 5.5 / H), ncols=2, handlelength=1.1, handleheight=.8, handletextpad=.3, columnspacing=1.1, borderpad=0, borderaxespad=0, fontsize=8)
    a = g.ax(200, y0, 92, h); a.fill_between([0, 104], [0, 104], [104, 104], color=mix(BRICK, .95), lw=0, zorder=0); a.plot([0, 104], [0, 104], color=INK, lw=.8, ls=dash(3, 1.6), zorder=1)
    for x, y, d, law in D['pairs']: a.plot(100 * x, 100 * y, MK[d], ms=4.8, mfc=mix(DC[d], .35) if law else 'white', mec=DC[d], mew=.9, zorder=4 if law else 3, clip_on=False)
    a.set_xlim(0, 104); a.set_ylim(0, 104); a.set_xticks([0, 25, 50, 75, 100]); a.set_yticks([0, 25, 50, 75, 100]); a.set_xlabel(f"{NAME[D['best']]} (%)"); g.head(170, 200, 'b', 'PARITY (%)')
    q = [plt.Line2D([], [], ls='', marker=MK[d], ms=4.6, mfc=mix(DC[d], .35), mec=DC[d], mew=.9) for d in MK] + [plt.Line2D([], [], ls='', marker='o', ms=4.6, mfc='white', mec=SLATE, mew=.9)]; g.f.legend(q, ['air', 'power', 'heat, machines', 'without laws'], loc='center', bbox_to_anchor=(262 / W, 5.5 / H), ncols=4, handlelength=.7, handletextpad=.3, columnspacing=1.1, borderpad=0, borderaxespad=0, fontsize=8)
    a = g.ax(326, y0, 62, h); B5 = D['bins']
    for m, c, mk, ls, t, dy in (('PARITY', BRICK, 'o', SOLID, 'PARITY', -11), ('Scorer', PLUM, '^', dash(2, 1.1), 'single-\nchannel\nmodel', -11)):
        y = 100 * np.array(B5[m])
        a.plot(range(4), y, ls=ls, color=c, lw=1.6, zorder=4); a.plot(range(4), y, ls='', marker=mk, ms=4.8, mfc=mix(c, .45), mec=c, mew=.9, zorder=5, clip_on=False); a.text(*((-.1, 94) if m == 'PARITY' else (3.15, 25)), t, fontsize=FS, color=DARK[c], linespacing=.92, va='center', ha='left' if m == 'PARITY' else 'right', fontweight='semibold' if m == 'PARITY' else 'normal')
    a.set_xticks(range(4)); a.set_xticklabels(['0', '1', '2–3', '4+']); a.set_xlim(-.2, 3.2); a.set_ylim(0, 104); a.set_yticks([0, 25, 50, 75, 100]); a.grid(axis='y', color=RULE, lw=.5); a.set_axisbelow(True); a.set_xlabel('Correct matches'); g.head(303, 326, 'c', 'Accuracy (%)')
    a = g.ax(424, y0, 80, h); L = D['library']; x = [100 * v[0] / 23 for v in L]; y = [100 * v[1] for v in L]; e = np.array([v[2:] for v in L]) * 100; a.fill_between(x, e[:, 0], e[:, 1], color=mix(BRICK, .87), lw=0, zorder=1); a.plot(x, y, color=BRICK, lw=1.7, zorder=4); a.plot(x, y, 'o', ms=4.8, mfc=mix(BRICK, .45), mec=BRICK, mew=.9, zorder=5, clip_on=False)
    w = 100 * D['wrong']; a.plot(100, w, 'X', ms=7, mfc='white', mec=INK, mew=1.1, zorder=6, clip_on=False); a.annotate('wrong\nconstants', (100, w), xytext=(-7, 1), textcoords='offset points', ha='right', va='center', fontsize=8, linespacing=.95)
    a.set_xlim(-3, 104); a.set_ylim(40, 86); a.set_yticks([40, 50, 60, 70, 80]); a.set_xticks([0, 25, 50, 75, 100]); a.grid(axis='y', color=RULE, lw=.5); a.set_axisbelow(True); a.set_xlabel('Laws in the library (%)'); g.head(401, 424, 'd', 'Accuracy (%)')
    return g.save('fig3_accuracy')

def fig4():
    D = DATA['fig4']; LAB = [tuple(l) for l in D['lab']]; y = D['y']; X = np.array(D['X']); B0, B1 = np.array(D['before']), np.array(D['after']); ck = D['checks']; N = len(y); wt = np.array([c['w'] for c in ck]); true = np.array([c['true'] for c in ck])
    QC = {'V': WOOD, 'I': PLUM, 'S': BLUE, 'P': NAVY, 'Q': BRICK, 'PF': SAGE, 'f': SLATE}; US = {'frac': 'frac.', 'degC': '°C', 'degF': '°F'}; QN = {'PF': 'cos φ', 'om': 'ω', 'tau': 'τ', 'Td': 'T$_d$'}; nm = lambda l: f"{QN.get(LAB[l][0], LAB[l][0])}, {US.get(LAB[l][1], LAB[l][1])}"
    order = sorted(range(N), key=lambda i: ['V', 'I', 'S', 'P', 'Q', 'PF', 'f'].index(LAB[y[i]][0])); pos = {c: k for k, c in enumerate(order)}
    H = 161; g = Fig(H); wa = 288; ax = g.ax(0, 0, wa, H); ax.set_xlim(0, wa); ax.set_ylim(0, H); ax.axis('off'); Y = np.linspace(H - 26.5, 10.8, N); bh = 19.4; bx, bw, lx = 52, 54, 208; lw_ = wa - lx - 1
    for i in range(N):
        k = pos[i]; c = QC[LAB[y[i]][0]]; x = X[i]; lo, hi = np.quantile(x, [.005, .995]); v = np.clip((x - lo) / (hi - lo + 1e-12), -.05, 1.05); t = np.linspace(2, 44, len(x)); ax.fill_between(t, Y[k] - 8.6, Y[k] - 7.8 + v * 15.6, color=mix(c, .86), lw=0); ax.plot(t, Y[k] - 7.8 + v * 15.6, color=c, lw=.8)
        p0, p1 = B0[i].argmax(), B1[i].argmax(); ok = p0 == y[i]; box(ax, bx, Y[k] - bh / 2, bw, bh, mix(c, .90), r=3, z=6)
        t0 = ax.text(bx + bw / 2, Y[k] + 4.4, nm(p0), ha='center', va='center', fontsize=8, color=DARK[SLATE] if not ok else DARK[c], zorder=7); ax.text(bx + bw / 2, Y[k] - 5., nm(p1), ha='center', va='center', fontsize=F, color=DARK[c], fontweight='semibold', zorder=7)
        if not ok: g.f.canvas.draw(); e = t0.get_window_extent().transformed(ax.transData.inverted()); ax.plot([e.x0 - 1, e.x1 + 1], [Y[k] + 4.1] * 2, color=BRICK, lw=.9, zorder=8)
    uq = {}
    for k in np.where(true)[0]: uq.setdefault((ck[k]['law'], tuple(sorted(i for i, _ in ck[k]['m']))), k)
    tl = sorted(uq.values(), key=lambda k: np.mean([pos[i] for i, _ in ck[k]['m']])); CY = np.linspace(H - 27.5, 11.8, len(tl)); k3, k9 = ('√3', '3') if D['v0'] > 300 else ('3', '9')
    LT = {'S=VI': f'S = {k3} V I', 'P=S.PF': 'P = S cos φ', 'S|P,Q': 'S = √(P² + Q²)', 'PF|P,Q': 'cos φ from P, Q', 'P=VI.PF': f'P = {k3} V I cos φ', 'PQ=VI': f'√(P²+Q²) = {k3} V I', 'P=VI': 'P = V I'}; rng = np.random.default_rng(0); fa = rng.permutation(np.where(~true)[0])[:46]
    for k in fa:
        yy = rng.uniform(5, H - 20); s = np.clip(wt[k] / 14, 0, 1)
        for i, _ in ck[k]['m']: ax.plot(*bezier((bx + bw, Y[pos[i]]), (176, yy), .5).T, color=mix(SLATE, .66), lw=.35 + .5 * s, zorder=2)
        ax.plot(176, yy, 'o', ms=2, mfc='white', mec=mix(SLATE, .25), mew=.55, zorder=3)
    cc = [BLUE, SAGE, PLUM, OCHRE, BRICK, NAVY, SLATE]
    for j, k in enumerate(tl):
        c = cc[j]; m = abs(ck[k]['d']) + ck[k]['s']
        for i, _ in ck[k]['m']: ribbon(ax, bezier((bx + bw, Y[pos[i]]), (lx, CY[j]), .55), QC[LAB[y[i]][0]], c, .7 + 1.7 * np.clip(wt[k] / 14, 0, 1), z=4 + .1 * j, halo=.7)
        box(ax, lx, CY[j] - 10.3, lw_, 20.6, mix(c, .91), r=2.6, z=8); ax.text(lx + lw_ / 2, CY[j] + 4.7, LT[ck[k]['law']], ha='center', va='center', fontsize=FS, color=DARK[c], fontweight='medium', zorder=9); ax.text(lx + lw_ / 2, CY[j] - 5.2, 'misfit < 0.001' if m < 1e-3 else f'misfit {m:.3f}', ha='center', va='center', fontsize=8, zorder=9)
    for x, t in ((29, 'channel'), (bx + bw / 2, 'label'), (lx + lw_ / 2, 'law')): g.text(x, H - 9.5, t, F, ha='center', fontweight='medium')
    g.text(157, H - 9.5, f'{len(ck)} matches', F, ha='center', color=DARK[SLATE]); g.text(2, H - 9.5, 'a', FL, fontweight='bold')
    use = sorted({int(l) for l in y} | {int(b.argmax()) for b in B0} | set(np.where(B0.max(0) > .16)[0].tolist()), key=lambda l: l)[:26]; tf = [int(y[i]) for i in order]; rows = (tf + [l for l in use if l not in tf])[:16]; nr = len(rows); yb, hb = 26, H - 26 - 14
    for q, (b, t) in enumerate(((B0, 'Before'), (B1, 'After'))):
        a = g.ax(350 + q * 84, yb, 78, hb); a.set_xlim(0, N); a.set_ylim(nr, 0); sx, sy = N / 78, nr / hb
        for r, l in enumerate(rows):
            for k, i in enumerate(order): a.add_patch(Rectangle((k + .4 * sx, r + .4 * sy), 1 - .8 * sx, 1 - .8 * sy, fc=SKY(np.sqrt(b[i][l])), ec='none'))
        for k, i in enumerate(order): r = rows.index(int(y[i])); a.add_patch(Rectangle((k + .4 * sx, r + .4 * sy), 1 - .8 * sx, 1 - .8 * sy, fc='none', ec=DARK[OCHRE], lw=1.1, zorder=5))
        a.set_xticks(np.arange(N) + .5); a.set_xticklabels([QN.get(LAB[y[i]][0], LAB[y[i]][0]) for i in order], rotation=90, fontsize=8); a.set_yticks(np.arange(nr) + .5); a.set_yticklabels([nm(l) for l in rows] if q == 0 else [], fontsize=8); a.tick_params(length=0, pad=1.5); a.tick_params(axis='x', pad=2.2); [s.set_visible(False) for s in a.spines.values()]; g.text(350 + q * 84 + 39, H - 9.5, t, F, ha='center', fontweight='medium')
    g.text(300, H - 9.5, 'b', FL, fontweight='bold')
    return g.save('fig4_decoding')

def fig5():
    D, E8 = DATA['new5'], DATA['fig8']; H = 147; g = Fig(H); y0, h = 40, 92; ax = g.ax(98, y0, 66, h); R = [r for r in [('PARITY', 'PARITY', BRICK, '////'), ('Votes', 'without agreement', BRICK, None), ('Pairs + learned weights', 'pairwise classifier', SAGE, None), ('LightGBM + learned weights', 'LightGBM, learned', SLATE, None), ('LightGBM + laws', 'LightGBM with laws', SLATE, None), ('Scorer', 'single-channel model', PLUM, '....')] if r[0] in DATA['new5a']][::-1]
    for i, (k, t, c, ht) in enumerate(R): v = np.array(DATA['new5a'][k]) * 100; bar(ax, i, v[0], .7, c, ht, horizontal=True); ax.text(v[0] - 2, i - .04, f'{v[0]:.1f}', ha='right', va='center', fontsize=8, color=INK, zorder=8, path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])
    ax.set_xlim(0, 82); ax.set_ylim(-.55, len(R) - .45); ax.set_yticks(range(len(R))); ax.set_yticklabels([t for _, t, _, _ in R], fontsize=8); ax.tick_params(axis='y', length=0); ax.set_xticks([0, 40, 80]); ax.set_xlabel('Accuracy (%)'); g.head(2, 84, 'a', 'Held-out systems')
    ax = g.ax(198, y0, 106, h); CC = [('scorer', PLUM, 'without laws', '....'), ('held out', OCHRE, 'new family', None), ('full', BRICK, 'known family', '////')]
    for i, f in enumerate(('humid air', 'electric power', 'rotation', 'heat flow')):
        for j, (k, c, _, ht) in enumerate(CC):
            v = E8['heldout'][f][k][0] * 100; bar(ax, i + (j - 1) * .28, v, .25, c, ht)
            if k == 'held out': ax.text(i + .135, v + 2.5, f'{v:.1f}', ha='right', va='bottom', fontsize=8, color=DARK[OCHRE])
    ax.set_xlim(-.5, 3.5); ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100]); ax.set_xticks(range(4)); ax.set_xticklabels(['humid\nair', 'electric\npower', 'rota-\ntion', 'heat\nflow'], fontsize=7.4, linespacing=.9); ax.tick_params(axis='x', length=0, pad=2.5); ax.set_ylabel('Accuracy (%)', labelpad=.5); g.head(174, 198, 'b', 'Law families')
    ax = g.ax(335, y0, 64, h)
    Q = DATA['new5c']
    for m, c, mk, ls, w_, t in (('Votes', OCHRE, 'D', dash(5, 1.2, 1.2, 1.2), 1.2, 'without\nagreement'), ('PARITY', BRICK, 'o', SOLID, 1.7, 'with agreement')):
        y = np.array(Q[m]) * 100; ax.plot(range(3), y, color=c, ls=ls, lw=w_, zorder=4 + (m == 'PARITY')); ax.plot(range(3), y, ls='', marker=mk, ms=4.6, mfc=mix(c, .45), mec=c, mew=.9, zorder=5 + (m == 'PARITY'), clip_on=False)
    ax.text(2.2, 100.5, 'with\nagreement', fontsize=8, color=BRICK, ha='right', va='top', fontweight='semibold', linespacing=.92); ax.text(-.1, 77.5, 'without\nagreement', fontsize=8, color=DARK[OCHRE], ha='left', va='center', linespacing=.92)
    ax.set_xticks(range(3)); ax.set_xticklabels(['10', '30', '50']); ax.set_xlim(-.2, 2.2); ax.set_ylim(70, 100); ax.set_yticks([70, 80, 90, 100]); ax.grid(axis='y', color=RULE, lw=.5); ax.set_axisbelow(True); ax.set_xlabel('Wrong units (%)'); g.head(313, 335, 'c', 'Correct (%)')
    ax = g.ax(430, y0, 74, h); ax.plot([0, 100], [0, 100], color=INK, lw=.8, ls=dash(3, 1.6), zorder=1)
    for m, c, mk, ls in (('Pairs + learned weights', SAGE, 's', dash(4.5, 1.3)), ('LightGBM + laws', SLATE, 'v', dash(2, 1.1)), ('PARITY', BRICK, 'o', SOLID)): b = np.array([x for x in DATA['calib5'][m] if x]) * 100; ax.plot(b[:, 0], b[:, 1], color=c, ls=ls, lw=1.6 if m == 'PARITY' else 1.2, zorder=4 if m == 'PARITY' else 3); ax.scatter(b[:, 0], b[:, 1], s=6 + 1.4 * b[:, 2], marker=mk, fc=mix(c, .45), ec=c, lw=.8, zorder=5 if m == 'PARITY' else 3.5, clip_on=False)
    ax.set_xlim(0, 101); ax.set_ylim(0, 101); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100]); ax.set_xlabel('Probability (%)'); g.head(408, 430, 'd', 'Accuracy (%)'); 
    hp = lambda c, ht: Rectangle((0, 0), 1, 1, fc=mix(c, .52), ec=mix(c, .15), lw=0, hatch=ht); hl = lambda c, ls, mk: plt.Line2D([], [], color=c, ls=ls, lw=1.4, marker=mk, ms=4.4, mfc=mix(c, .45), mec=c, mew=.9); x = 22
    for hh, tt, w1, tw in (((hp(BRICK, '////'), hl(BRICK, SOLID, 'o')), 'PARITY', 27, 32), ((hp(OCHRE, None),), 'family absent from training', 12, 104), ((hp(PLUM, '....'),), 'single-channel model', 12, 80), ((hp(SAGE, None), hl(SAGE, dash(4.5, 1.3), 's')), 'pairwise classifier', 27, 72), ((hp(SLATE, None), hl(SLATE, dash(2, 1.1), 'v')), 'LightGBM', 27, 38)): g.f.legend([hh], [tt], loc='center left', bbox_to_anchor=(x / W, 6.2 / H), handler_map={tuple: HandlerTuple(ndivide=None, pad=.25)}, handlelength=w1 / FS, handletextpad=.3, borderpad=0, handleheight=.7, fontsize=8); x += w1 + tw + 9
    return g.save('fig5_generalization')

CM = {'PARITY': (BRICK, 'o', SOLID, None), 'Pairwise': (SAGE, 's', dash(4.5, 1.3), '////'), 'Scorer': (PLUM, '^', dash(2, 1.1), '....'), 'ExtraTrees': (BLUE, 'D', dash(5, 1.2, 1.2, 1.2), None), 'Rule': (OCHRE, 'D', dash(5, 1.2, 1.2, 1.2), None)}
def fig6():
    D = DATA['fig6']; H = 157; g = Fig(H); LT = ['S = VI', 'P = S cos φ', 'S = √(P²+Q²)', 'cos φ from P, Q', 'P = VI cos φ', '√(P²+Q²) = VI']; ER = ['V in kV', 'I in mA', 'S in kVA', 'P in kW', 'Q in kvar', 'cos φ in %', 'V kV, I mA', 'V, powers k']; sh = np.array(D['shift'])
    rh = 13; h = 6 * rh; y1 = 57; w = 94; ax = g.ax(62, y1, w, h); ax.set_xlim(0, 8); ax.set_ylim(6, 0); sx, sy = 8 / w, 6 / h; LC = lambda v: mix(BLUE if v < 0 else BRICK, .42 if abs(v) > 2.5 else .62 if abs(v) > 1 else .85)
    for (c, r), v in np.ndenumerate(sh):
        on = abs(v) > .02; ax.add_patch(Rectangle((c + .5 * sx, r + .5 * sy), 1 - sx, 1 - sy, fc=LC(v) if on else '#F2F4F7', ec='none'))
        if on: ax.text(c + (.5 if abs(v) > .5 else .96), r + .53, (f'{v:+.0f}' if abs(v) > .5 else f'{v:+.1f}').replace('-', '−'), ha='center' if abs(v) > .5 else 'right', va='center', fontsize=8)
    ax.text(7.02, 3, 'undetectable', ha='center', va='center', fontsize=8, color=DARK[OCHRE], fontweight='semibold', rotation=90); ax.plot([6, 6], [0, 6], color=OCHRE, lw=1.1, zorder=5)
    ax.set_xticks(np.arange(8) + .5); ax.set_xticklabels(ER, rotation=90, fontsize=8); ax.set_yticks(np.arange(6) + .5); ax.set_yticklabels(LT, fontsize=8); ax.tick_params(length=0, pad=1.5); [s.set_visible(False) for s in ax.spines.values()]; g.head(2, 62, 'a', 'Shift of each law')
    y0, h = 48, 94.5; ax = g.ax(188, y0, 82, h); S5, n5 = DATA['single5'], DATA['single n5']
    for i, c in enumerate((3, 2, 0)):
        for j, m in enumerate(('PARITY', 'Rule', 'Pairwise')):
            v = S5[m][str(c)] * 100; bar(ax, i + (j - 1) * .28, v, .25, CM[m][0], CM[m][3])
            if m == 'PARITY': ax.text(i - (.4 if i < 2 else .28), v + 2, f'{v:.1f}', ha='left' if i < 2 else 'center', va='bottom', fontsize=8, color=BRICK, zorder=8)
    ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 112); ax.set_xticks(range(3)); ax.set_xticklabels([f"one\n({n5['3']})", f"several\n({n5['2']})", f"no law\n({n5['0']})"], fontsize=7.5, linespacing=.95); ax.tick_params(axis='x', length=0, pad=2.5); ax.set_yticks([0, 50, 100]); ax.set_xlabel('Possible repairs'); g.head(164, 188, 'b', 'Units restored (%)')
    N6 = DATA['repair5']; T6 = [.5, 1, 2, 5, 10, 20, 40]
    for x0, k, l, t in ((302, 'unit', 'c', 'Wrong units'), (414, 'label', 'd', 'Wrong quantities')):
        ax = g.ax(x0, y0, 98, h); ax.fill_between([.7, 42], [.7, 42], [.01, .01], color=mix(BRICK, .95), lw=0, zorder=0); ax.plot([.7, 42], [.7, 42], color=INK, lw=.9, ls=dash(3, 1.6), zorder=2)
        for m, (c, mk, ls, _) in CM.items():
            if m not in N6[k]: continue
            x, y = np.array(N6['x'][k]), np.array(N6[k][m]); ax.plot(x, y, color=c, ls=ls, lw=1.7 if m == 'PARITY' else 1.2, zorder=5 if m == 'PARITY' else 3); ax.plot(x, y, ls='', marker=mk, ms=4.6, mfc=mix(c, .45), mec=c, mew=.9, zorder=5.1 if m == 'PARITY' else 3.1)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.8, 38); ax.set_ylim(.5, 42); ax.set_xticks([1, 2, 5, 10, 30]); ax.set_xticklabels(['1', '2', '5', '10', '30']); ax.set_yticks([1, 3, 10, 30]); ax.set_yticklabels(['1', '3', '10', '30'] if k == 'unit' else []); ax.minorticks_off(); ax.grid(axis='y', color=RULE, lw=.5); ax.set_axisbelow(True); ax.set_xlabel('Wrong before repair (%)'); g.head(x0 - (24 if k == 'unit' else 13), x0, l, t)
        if k == 'unit': ax.set_ylabel('Wrong after repair (%)', labelpad=.5)
    H_ = [(Rectangle((0, 0), 1, 1, fc=mix(CM[m][0], .52), ec=mix(CM[m][0], .15), lw=0, hatch=CM[m][3]), plt.Line2D([], [], color=CM[m][0], ls=CM[m][2], lw=1.4, marker=CM[m][1], ms=4.4, mfc=mix(CM[m][0], .45), mec=CM[m][0], mew=.9)) for m in ('PARITY', 'Rule', 'Pairwise')] + [(plt.Line2D([], [], color=PLUM, ls=dash(2, 1.1), lw=1.4, marker='^', ms=4.4, mfc=mix(PLUM, .45), mec=PLUM, mew=.9),), (plt.Line2D([], [], color=INK, ls=dash(3, 1.6), lw=.9),)]; x = 34
    for hh, t, w1, tw in zip(H_, ['PARITY', 'consistency rule', 'pairwise classifier', 'single-channel model', 'no repair'], (27, 27, 27, 17, 17), (32, 62, 72, 80, 40)): g.f.legend([hh], [t], loc='center left', bbox_to_anchor=(x / W, 6.2 / H), handler_map={tuple: HandlerTuple(ndivide=None, pad=.25)}, handlelength=w1 / FS, handletextpad=.3, borderpad=0, handleheight=.7, fontsize=8); x += w1 + tw + 11
    return g.save('fig6_repair')

def fig7():
    D = DATA['fig9']; H = 158; g = Fig(H); wa = 330; ax = g.ax(132, 0, 272, H); ax.set_xlim(0, wa); ax.set_ylim(0, H); ax.axis('off'); QS = ['T', 'Td', 'RH', 'p', 'v']; QC = {'T': BRICK, 'Td': OCHRE, 'RH': BLUE, 'p': PLUM, 'v': SAGE}; QN = {'T': 'Temperature', 'Td': 'Dew point', 'RH': 'Humidity', 'p': 'Air pressure', 'v': 'Wind speed'}
    cols = D['cols']; n = len(cols); PN = ['T', 'T max', 'T min', 'RH', 'RH max', 'RH min', 'T$_d$', 'T$_d$ max', 'T$_d$ min', 'pressure', 'wind', 'gust']; mass = np.array(D['mass']); Y = np.linspace(H - 22.5, 6.5, n); bh = 10.2; dec = mass.argmax(1); cnt = [int((dec == k).sum()) for k in range(5)]; gp = (Y[0] - Y[-1] + bh - sum(cnt) * bh) / 4; top = Y[0] + bh / 2; node = {}
    for k, q in enumerate(QS): node[q] = (top, top - cnt[k] * bh); top -= cnt[k] * bh + gp
    slot = {q: node[q][0] for q in QS}
    for i in range(n):
        c = QC[QS[dec[i]]]; bad = D['wrong'][i]; ax.text(48, Y[i] - .3, PN[i], ha='right', va='center', fontsize=FS, color=BRICK if bad else INK, fontweight='medium' if bad else 'normal')
        if bad: ax.plot(5, Y[i], 'x', ms=4, color=BRICK, mew=1.3)
        elif i in (2, 10, 11): ax.plot(5, Y[i], 'o', ms=3.8, mfc='white', mec=SLATE, mew=1.1)
        v = np.array([x for x in D['sample'][cols[i]] if x is not None]); u = (v - v.min()) / np.ptp(v); t = np.linspace(54, 142, len(v)); ax.fill_between(t, Y[i] - 5.1, Y[i] - 4.7 + u * 9.4, color=mix(c, .84), lw=0); ax.plot(t, Y[i] - 4.7 + u * 9.4, color=c, lw=.7)
        for k in np.argsort(-mass[i]):
            m = mass[i, k]; q = QS[k]
            if m < .10: continue
            if k == dec[i]: y1 = slot[q] - bh / 2; slot[q] -= bh
            else: y1 = np.mean(node[q])
            ribbon(ax, bezier((146, Y[i]), (246, y1), .5), mix(QC[q], .72), mix(QC[q], .42), bh * m * (.86 if k == dec[i] else .5), z=3 + (k == dec[i]) + .01 * i, halo=1. if k == dec[i] else 0)
    for k, q in enumerate(QS): a, b = node[q]; box(ax, 246, b + .5, 78, a - b - 1, mix(QC[q], .88), r=3, z=8); ax.text(285, (a + b) / 2 - .3, QN[q], ha='center', va='center', fontsize=F, color=DARK[QC[q]], fontweight='semibold', zorder=9)
    for x, t, ha in ((48, 'Name', 'right'), (98, 'Values', 'center'), (285, 'Decoded', 'center')): g.text(132 + x * 272 / 330, H - 9.5, t, F, ha=ha, fontweight='medium')
    g.text(134, H - 9.5, 'b', FL, fontweight='bold')
    ax = g.ax(38, 28, 84, 110); rng = np.random.default_rng(3); K = ['air', 'power', 'machine']
    for d, bad, v in DATA['new7']:
        y = K[::-1].index(d)
        if bad: ax.plot(100 * v, y + rng.uniform(-.3, .3), 'x', ms=5, color=BRICK, mew=1.4, zorder=5, clip_on=False)
        else: ax.plot(100 * v, y + rng.uniform(-.34, .34), MK[d], ms=3.4, mfc=mix(DC[d], .55), mec=DC[d], mew=.55, zorder=3, clip_on=False)
    ax.set_xlim(-4, 104); ax.set_ylim(-.5, 2.5); ax.set_yticks(range(3)); ax.set_yticklabels(['heat,\nmachines', 'power', 'air'], fontsize=7.6, linespacing=.95); ax.tick_params(axis='y', length=0, pad=1.5); ax.set_xticks([0, 50, 100]); ax.set_xlabel('Probability (%)'); [ax.axhline(q, color=RULE, lw=.6, zorder=0) for q in (.5, 1.5)]; g.head(2, 38, 'a', 'Published labels')
    ax = g.ax(424, 28, 82, 110); A7 = DATA['new7c']; K7 = [('PARITY', 'PARITY', BRICK), ('pairs', 'pairwise classifier', SAGE), ('Scorer', 'single-channel model', PLUM), ('range', 'range check', SLATE)][::-1]
    for i, (k, t, c) in enumerate(K7):
        for q, (n, dy, cc, ht) in enumerate((('found', .02, c, None), ('fixed', -.25, mix(c, .45), '////'))): v = A7[k][n]; na = k == 'range' and n == 'fixed'; na or bar(ax, i + dy, max(v, .05), .25, cc, ht, horizontal=True); ax.text(v + .22, i + dy - .01, 'n/a' if na else f'{v:.1f}', va='center', ha='left', fontsize=8)
        ax.text(0, i + .32, t, fontsize=8, va='center', ha='left', color=DARK[c], fontweight='semibold' if k == 'PARITY' else 'medium')
    ax.set_ylim(-.5, 3.55); ax.set_yticks([]); ax.set_xlim(0, 7.9); ax.set_xticks([0, 2, 4, 6]); ax.set_xlabel('Columns (of 7)'); g.head(412, 424, 'c', 'Rejected, corrected')
    return g.save('fig7_files')

def fig8():
    D = DATA['field5']; ms = [('Scorer', PLUM, '^', dash(2, 1.1), '....'), ('ExtraTrees', BLUE, 'D', dash(5, 1.2, 1.2, 1.2), None), ('LightGBM + laws', SLATE, 'v', dash(3, 1.2), None), ('Pairs + learned weights', SAGE, 's', dash(4.5, 1.3), '////'), ('PARITY', BRICK, 'o', SOLID, None)]; H = 133; g = Fig(H); y0, h = 28, 79; CL = D["('clean', None)"]; hi = 90
    ax = g.ax(29, y0, 94, h)
    for i, k in enumerate(("('clean', None)", "('separate', None)")):
        for j, m in enumerate([q for q in ms[::-1] if q[0] != 'ExtraTrees']):
            v = np.array(D[k][m[0]]) * 100; x = i + (j - 1.5) * .21; bar(ax, x, v[0], .19, m[1], m[4]); ax.plot([x] * 2, v[1:], color=INK, lw=.6, zorder=6)
            if m[0] == 'PARITY': ax.text(x, v[2] + 1.6, f'{v[0]:.1f}', ha='center', va='bottom', fontsize=8, color=BRICK)
    ax.set_xlim(-.5, 1.5); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xticks([0, 1]); ax.set_xticklabels(['published\nvalues', 'independent\nerrors'], linespacing=.92); ax.tick_params(axis='x', length=0, pad=2); ax.set_ylabel('Accuracy (%)', labelpad=.5); g.head(2, 29, 'a', 'Device errors', y=H - 20)
    K = [('noise', 'Noise', 'Noise (% of the SD)', 100, 0.), ('skew', 'Clocks', 'Shift (samples)', 1, 0), ('drop', 'Missing channels', 'Missing (%)', 100, None), ('merge', 'Shared gateway', 'Systems', 1, 1)]; w, gp, x0 = 84, 10, 153
    for i, (k, tt, t, sc, clean) in enumerate(K):
        p = x0 + i * (w + gp); ax = g.ax(p, y0, w, h); q = {}
        for kk, v in D.items():
            z = eval(kk) if kk.startswith('(') else None
            if z and z[0] == k: q[z[1]] = v
        if clean is not None: q[clean] = CL
        for m, c, mk, ls, _ in ms:
            v = sorted(q); x = np.arange(len(v)); y = np.array([q[a][m] for a in v]) * 100
            if m == 'PARITY': ax.fill_between(x, y[:, 1], y[:, 2], color=mix(c, .87), lw=0, zorder=1)
            ax.plot(x, y[:, 0], color=c, ls=ls, lw=1.7 if m == 'PARITY' else 1.1, zorder=5 if m == 'PARITY' else 3); ax.plot(x, y[:, 0], ls='', marker=mk, ms=4.2 if m == 'PARITY' else 3.4, mfc=mix(c, .45), mec=c, mew=.8, zorder=5.1 if m == 'PARITY' else 3.1)
        ax.set_xticks(x); ax.set_xticklabels([f'{a * sc:g}' for a in v]); ax.set_xlim(-.25, len(v) - .75); ax.set_ylim(30, hi); ax.set_yticks([40, 60, 80]); ax.grid(axis='y', color=RULE, lw=.5); ax.set_axisbelow(True); ax.set_xlabel(t)
        if i: ax.set_yticklabels([]); ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
        g.head(p - (22 if i == 0 else 1), p if i == 0 else p + 8.5, 'bcde'[i], tt, y=H - 20)
    g.f.legend([(Rectangle((0, 0), 1, 1, fc=mix(c, .52), ec=mix(c, .15), lw=0, hatch=ht), plt.Line2D([], [], color=c, ls=ls, lw=1.6 if m == 'PARITY' else 1.2, marker=mk, ms=4.2, mfc=mix(c, .45), mec=c, mew=.8)) if m != 'ExtraTrees' else (plt.Line2D([], [], color=c, ls=ls, lw=1.2, marker=mk, ms=4.2, mfc=mix(c, .45), mec=c, mew=.8),) for m, c, mk, ls, ht in ms[::-1]], ['PARITY', 'pairwise classifier', 'LightGBM with laws', 'ExtraTrees', 'single-channel model'], loc='center', bbox_to_anchor=(.5, (H - 5) / H), ncols=5, handler_map={tuple: HandlerTuple(ndivide=None, pad=.25)}, handlelength=3., columnspacing=1.4, handletextpad=.4, borderpad=0, fontsize=8)
    return g.save('fig8_robust')

if __name__ == '__main__':
    for k in sys.argv[1:] or '2345678': f = globals()['fig' + k](); w, h = f.get_size_inches(); print(k, f'{w * 25.4:.1f} x {h * 25.4:.1f} mm', f'{w / h:.2f}:1'); plt.close(f)
