"""Figure 1. Method overview (one panel, no results)."""
from figstyle import *; U = 716; HU = 254; K = W / U; rng = np.random.default_rng(4)                  # 716 units across the text width
def main():
    g = Fig(HU * K); ax = g.ax(0, 0, W, HU * K); ax.set_xlim(0, U); ax.set_ylim(0, HU); ax.axis('off'); px = lambda v: v / K                                      # points to units
    T = lambda x, y, s, size=FS, c=INK, ha='center', va='center', w='normal', z=12, **k: ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w, zorder=z, **k)
    B = lambda x, y, w, h, fc, ec='none', lw=.8, r=4., z=3: box(ax, x, y, w, h, fc, ec, lw, r, z)
    def arrow(p, q, c=SLATE, lw=1.1, z=6, ms=6.5): ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=z))
    def poly(pts, c, lw=1.1, ls='-', z=5, head=True):
        ax.plot(*np.array(pts).T, color=c, lw=lw, ls=ls, zorder=z, solid_joinstyle='round')
        if head: a, b = np.array(pts[-2], float), np.array(pts[-1], float); d = (b - a) / np.hypot(*(b - a)); arrow(tuple(b - d), tuple(b), c, lw, z)
    def bars(x0, y0, b, c, i, h=19.):
        ax.plot([x0 - 1, x0 + 26], [y0, y0], color=mix(INK, .5), lw=.6, zorder=6)
        for k, v in enumerate(b): ax.add_patch(Rectangle((x0 + .3 + k * 4.4, y0), 3.4, v * h, fc=mix(c, .12) if k == i % 6 else mix(c, .62), ec='none', zorder=6))
    CH = [('T', BRICK, '°C  °F  K'), ('RH', BLUE, '%  frac.'), ('Td', OCHRE, '°C  °F  K'), ('e', SAGE, 'hPa  kPa'), ('V', WOOD, 'V  kV  mV'), ('I', PLUM, 'A  mA'), ('P', NAVY, 'W  kW  MW')]; N = 7; Y = np.linspace(209, 17.5, N); x_ = np.linspace(0, 1, 160)
    base = np.sin(2 * np.pi * 2.2 * x_); walk = lambda k: np.convolve(rng.standard_normal(260), np.ones(k) / k, 'valid')[:160]; load = np.repeat(rng.random(16), 10)
    wave = [base + .25 * walk(9), -base + .5 * walk(9), .8 * walk(40) + .2 * base, .9 * walk(40) + .35 * base, .12 * walk(5) - .25 * load, load + .06 * walk(3), load + .10 * walk(3)]; top = 243
    # 1 anonymous channels
    T(4, top, 'Channels', F, DARK[SLATE], 'left', w='semibold')
    for i, (q, c, u) in enumerate(CH):
        w = wave[i]; w = (w - w.min()) / np.ptp(w); B(3, Y[i] - 13.5, 81, 27, mix(c, .93), r=4); ax.fill_between(23 + x_ * 57, Y[i] - 11, Y[i] - 10 + w * 21, color=mix(c, .80), lw=0, zorder=3.5); ax.plot(23 + x_ * 57, Y[i] - 10 + w * 21, color=c, lw=1., zorder=4); T(12.5, Y[i], rf'$x_{i+1}$', F)
    # 2 unit-equivariant scorer
    B(100, 0, 162, HU - .5, mix(BLUE, .945), r=6, z=1); T(107, top, 'Single-channel model', F, DARK[BLUE], 'left', w='semibold'); SX = 195
    for i, (q, c, u) in enumerate(CH):
        us = u.split('  '); n = len(us); ys = Y[i] + np.linspace(10.8, -10.8, n) if n == 3 else Y[i] + np.array([7.5, -7.5])
        for a, yy in zip(us, ys): ribbon(ax, bezier((84, Y[i]), (113.5, yy)), mix(c, .1), mix(c, .4), .9, z=4.5); T(116, yy, a, 8, DARK[c], 'left'); ribbon(ax, bezier((139, yy), (SX - 21, 113 + (Y[i] - 113) * .55 + (yy - Y[i]) * .5)), mix(c, .55), mix(c, .25), .75, z=4)
    def tree(x, y, s, c):
        P = [(x + a * s, y + b * s) for a, b in [(0, 0), (-9, -10), (9, -10), (-14, -20), (-4, -20), (4, -20), (14, -20)]]
        for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)): ax.plot(*zip(P[a], P[b]), color=mix(c, .3), lw=.9, zorder=7)
        for k, p in enumerate(P): ax.add_patch(Circle(p, 2.6 if k < 3 else 2.9, fc='white' if k < 3 else mix(c, .55), ec=c, lw=.8, zorder=8))
    B(SX - 21, 38, 44, 150, mix(BLUE, .84), r=5, z=5)
    for k, yy in enumerate((179, 146, 113)): tree(SX + 1, yy, 1., (BLUE, NAVY, BLUE)[k])
    T(SX + 1, 73, r'$s(q,\tilde{x})$', F, NAVY); T(SX + 1, 53, r'$\tilde{x}=U^{-1}x$', 8, NAVY)
    for i, (q, c, u) in enumerate(CH):
        b = np.array([.35, .62, .5, .28, .55, .4]) * rng.uniform(.7, 1.15, 6); b[i % 6] = 1.; ribbon(ax, bezier((SX + 23, 113 + (Y[i] - 113) * .55), (230, Y[i])), mix(BLUE, .25), mix(c, .2), .9, z=4); bars(232, Y[i] - 10, b, c, i)
    T(258, 226, r'$s_v(\ell)$', 8, NAVY, 'right')
    # 3 law compiler
    B(272, 162, 292, HU - 162.5, mix(SAGE, .935), r=6, z=1); T(279, top, 'Law search', F, DARK[SAGE], 'left', w='semibold')
    for k, (s, c) in enumerate([(r'$e=e_s(T)\,RH$', SAGE), (r'$S=\sqrt{P^2\!+\!Q^2}$', BLUE), (r'$P=V\,I\,\cos\varphi$', PLUM), (r'$P=C\,\dot{V}\,\Delta T$', BRICK)]): B(278, 215.5 - k * 16.6, 76, 14.6, mix(c, .84), r=3, z=4); T(316, 222.6 - k * 16.6, s, 8, DARK[c])
    M = np.array([[1, 1, 0, -1, 0, 0, 0], [1, 1, -1, 0, 0, 0, 0], [0, 0, 1, -1, 0, 0, 0], [0, 1, 0, 0, 1, 0, -1], [0, 0, 0, 0, 1, 1, -1]]); mx, my, cs = 379, 183, 8.6
    for (r, k), v in np.ndenumerate(M):
        ax.add_patch(Rectangle((mx + k * cs + .6, my + (4 - r) * cs + .6), cs - 1.2, cs - 1.2, fc={1: mix(BLUE, .35), -1: mix(BRICK, .45), 0: 'white'}[v], ec='none', zorder=5))
        if v: ax.plot([mx + k * cs + 2.6, mx + (k + 1) * cs - 2.6], [my + (4.5 - r) * cs] * 2, color=INK, lw=.9, zorder=6); (ax.plot([mx + (k + .5) * cs] * 2, [my + (4 - r) * cs + 2.6, my + (5 - r) * cs - 2.6], color=INK, lw=.9, zorder=6) if v > 0 else None)
    for s in (-1, 1): xx = mx + 30.1 + s * 33.6; ax.plot([xx - s * 3, xx, xx, xx - s * 3], [my - 2, my - 2, my + 45, my + 45], color=INK, lw=.9, zorder=5)
    T(mx + 30, top, r'$H\,\log a=0$', FS); T(mx + 30, 172, 'parity matrix', 8, DARK[SLATE]); arrow((357, 205), (371, 205), SAGE); arrow((447, 205), (457, 205), SAGE)
    t = np.linspace(0, 1, 90); B(459, 181, 44, 49, 'white', r=3, z=4); r1 = .8 * np.convolve(rng.standard_normal(98), np.ones(9) / 9, 'valid'); r2 = np.convolve(rng.standard_normal(114), np.ones(25) / 25, 'valid') * 22
    ax.plot(462 + t * 38, 204 + r1, color=SAGE, lw=1.4, zorder=6); ax.plot(462 + t * 38, np.clip(213 + r2, 198, 227), color=BRICK, lw=1., ls=(0, (3, 1)), zorder=5.5); T(481, 189, r'$\delta_c,\ \sigma_c$', FS); T(479, 172, 'residual', 8, DARK[SLATE]); arrow((505, 205), (514, 205), SAGE)
    LY = [(519, np.linspace(190, 220, 4)), (534, np.linspace(185, 225, 5)), (550, [205.])]
    for (xa, ya), (xb, yb) in zip(LY[:-1], LY[1:]):
        for a in ya:
            for b in yb: ax.plot([xa, xb], [a, b], color=mix(OCHRE, .5), lw=.45, zorder=5)
    for k, (xa, ya) in enumerate(LY):
        for a in ya: ax.add_patch(Circle((xa, a), 2.8 if k < 2 else 4., fc=mix(OCHRE, .62 if k < 2 else .3), ec=OCHRE, lw=.8, zorder=6))
    T(535, top, r'$w_c=g_\psi(\cdot)$', FS, DARK[OCHRE]); T(531, 172, 'reliability', 8, DARK[SLATE])
    # 4 Tanner graph, unrolled
    B(272, 13, 292, 139.5, mix(PLUM, .95), r=6, z=1); VX, CX, VX2 = 304, 418, 532; VY = np.linspace(135.5, 36, N); CK = [((0, 1, 3), SAGE, 1), ((0, 1, 2), OCHRE, 1), ((2, 3), BRICK, 1), ((1, 4, 6), SLATE, 0), ((4, 5, 6), PLUM, 1), ((3, 5), SLATE, 0), ((0, 5, 6), SLATE, 0)]; CY = np.linspace(133.5, 38, 7)
    for i, (q, c, u) in enumerate(CH): ribbon(ax, bezier((258, Y[i]), (VX - 8, VY[i]), .6), mix(c, .25), mix(c, .05), 1.2, z=4)
    for k, (mem, c, ok) in enumerate(CK):
        for v in mem:
            for side, xv in ((0, VX + 8), (1, VX2 - 8)):
                p = bezier((xv, VY[v]), (CX - 7.5 if side == 0 else CX + 7.5, CY[k]), .5)
                if ok: ribbon(ax, p, CH[v][1], c, 1.7, z=5 + .01 * k, halo=.9)
                else: ax.plot(*p.T, color=mix(SLATE, .25), lw=.7, ls=(0, (2.5, 1.8)), zorder=4.4)
                q = p[7 + 5 * [j for j, m in enumerate(CK) if v in m[0]].index(k)]; ax.add_patch(Circle(q, 2.3, fc='white', ec=CH[v][1] if ok else SLATE, lw=.9, zorder=7))
                if ok: ax.add_patch(Circle(q, 1.05, fc=CH[v][1], ec='none', zorder=7.1))
                else: ax.plot([q[0] - 1.3, q[0] + 1.3], [q[1] - 1.3, q[1] + 1.3], color=SLATE, lw=.7, zorder=7.1)
    for k, (mem, c, ok) in enumerate(CK): B(CX - 7.5, CY[k] - 7, 15, 14, mix(c, .74 if ok else .92), c, 1. if ok else .7, 2.2, 8); T(CX, CY[k] - .2, rf'$c_{k+1}$', 8, INK if ok else DARK[SLATE])
    for xv in (VX, VX2):
        for i, (q, c, u) in enumerate(CH): ax.add_patch(Circle((xv, VY[i]), 8.1, fc=mix(c, .84), ec=c, lw=1.1, zorder=8)); T(xv, VY[i] - .2, rf'$\ell_{i+1}$', FS)
    T(361, 143.5, r'$\nu_{v\to c}$', FS, DARK[PLUM]); T(475, 143.5, r'$\mu_{c\to v}$', FS, DARK[PLUM])
    poly([(VX2, 27.5), (VX2, 21), (VX, 21), (VX, 27.5)], PLUM, 1.2); B(CX - 62, 15, 124, 12.6, 'white', r=4, z=9); T(CX, 21.4, 'sum-product rounds', FS, DARK[PLUM])
    poly([(557, 205), (557, 157.3), (CX, 157.3), (CX, 141.5)], OCHRE, 1.2, z=9); B(436, 150.5, 100, 14, mix(OCHRE, .84), r=4, z=10); T(486, 157.6, r'weight  $\gamma_{c\to v}\,w_c$', FS, DARK[OCHRE])
    # 5 decoded metadata
    B(574, 9, 142, HU - 9.5, mix(BRICK, .95), r=6, z=1); T(580, top, 'Decoded metadata', F, BRICK, 'left', w='semibold'); Z = np.linspace(209, 24, N); tag = [('T', '°F'), ('RH', '%'), ('T$_d$', 'K'), ('e', 'kPa'), ('V', 'V'), ('I', 'mA'), ('P', 'kW')]; wrong = {3: 'hPa', 6: 'W'}
    for i, (q, c, u) in enumerate(CH):
        b = np.full(6, .06) + rng.random(6) * .05; b[i % 6] = 1.; ribbon(ax, bezier((VX2 + 8, VY[i]), (580, Z[i]), .55), mix(c, .05), mix(c, .25), 1.5, z=4.6); bars(582, Z[i] - 10, b, c, i); arrow((610, Z[i]), (618.5, Z[i]), mix(c, .1), 1.)
        B(620, Z[i] - 9.5, 56, 19, mix(c, .82), r=5, z=6); T(633.5, Z[i] - .3, tag[i][0], F, DARK[c], w='semibold'); ax.plot([646.5] * 2, [Z[i] - 5.5, Z[i] + 5.5], color=mix(c, .4), lw=.7, zorder=7); T(661, Z[i] - .3, tag[i][1], FS)
        if i in wrong: T(701, Z[i] - .3, wrong[i], 8, BRICK); hw = 11 if i == 3 else 7.5; ax.plot([701 - hw, 701 + hw], [Z[i] - .6] * 2, color=BRICK, lw=1., zorder=13); arrow((688.5, Z[i]), (678, Z[i]), BRICK, 1.)
        else: ax.plot([694, 698, 706.5], [Z[i], Z[i] - 4.5, Z[i] + 5], color=SAGE, lw=1.5, zorder=8, solid_capstyle='round', solid_joinstyle='round')
    T(713, 227.5, 'recorded', FS, DARK[SLATE], 'right'); poly([(700, 9), (700, 6), (281, 6), (281, VY[0]), (VX - 8.5, VY[0])], SLATE, 1., ls=(0, (3.2, 1.8)), z=4.2, head=False)
    for i in range(N): ax.plot([281, VX - 9], [VY[i]] * 2, color=SLATE, lw=1., ls=(0, (2, 1.4)), zorder=4.2)
    B(288, .2, 264, 12.3, 'white', r=.5, z=11); T(420, 6.4, 'recorded labels enter as noisy observations', FS, DARK[SLATE]); return g.save('fig1_method')
if __name__ == '__main__': f = main(); w, h = f.get_size_inches(); print(1, f'{w * 25.4:.1f} x {h * 25.4:.1f} mm', f'{w / h:.2f}:1')
