"""Shared look of the figures. All sizes are final print points; the width equals \\textwidth of an IEEE two-column journal page (516 TeX pt)."""
import glob, json, os, matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
HERE = os.path.dirname(os.path.abspath(__file__)); W = 516 / 72.27 * 72                    # width in PostScript points
_own = glob.glob(os.path.join(HERE, 'Inter-*.ttf'))                                              # the bundled TrueType files embed cleanly in PDF, so they replace an installed OpenType copy
if _own: fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist if f.name != 'Inter']
for f in _own: fm.fontManager.addfont(f)
FONT = 'Inter' if any(f.name == 'Inter' for f in fm.fontManager.ttflist) else 'Arial'
INK, NAVY, BLUE, BRICK, OCHRE, SAGE, PLUM, SLATE, WOOD = '#22304A', '#24426B', '#4A6E9F', '#A2413D', '#B27C22', '#457F70', '#73527E', '#6C788B', '#876438'
DARK = {BLUE: '#34547F', OCHRE: '#855B12', SAGE: '#2F6154', SLATE: '#525D6E', BRICK: '#A2413D', PLUM: '#5F4169', NAVY: '#24426B', WOOD: '#6B4D28'}; RULE = '#E4E8EE'
SKY = LSC.from_list('sky', ['#F6F8FB', '#DCE6F0', '#B4C9DF', '#86A6C9', '#6A8FBA'])            # light sequential map, dark text stays readable on every shade
SAND = LSC.from_list('sand', ['#FCFAF5', '#F5E8CC', '#EBCF9C', '#DDAE77', '#CB8A68'])
F, FS, FL = 9, 8.5, 10                                                                         # labels and titles, ticks and legends, panel letters
mpl.rcParams.update({'font.family': FONT, 'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': FONT + ':italic', 'mathtext.bf': FONT + ':bold', 'mathtext.cal': FONT + ':italic', 'mathtext.sf': FONT, 'mathtext.tt': FONT,
    'font.size': F, 'axes.titlesize': F, 'axes.labelsize': F, 'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7, 'xtick.major.width': .7, 'ytick.major.width': .7, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 1.5,
    'legend.frameon': False, 'pdf.fonttype': 42, 'hatch.linewidth': .55, 'lines.dash_capstyle': 'butt'})
mix = lambda c, t, w='#FFFFFF': tuple(np.array(to_rgb(c)) * (1 - t) + np.array(to_rgb(w)) * t)
DATA = json.load(open(os.path.join(HERE, 'fig_data.json')))
class Fig:
    """figure of fixed width; axes and text are placed in points from the lower left corner"""
    def __init__(s, h): s.h = h; s.f = plt.figure(figsize=(W / 72, h / 72))
    def ax(s, x, y, w, h, **k): return s.f.add_axes([x / W, y / s.h, w / W, h / s.h], **k)
    def text(s, x, y, t, size=F, **k): return s.f.text(x / W, y / s.h, t, fontsize=size, **{'va': 'baseline', **k})
    def head(s, xl, xt, l, t='', y=None): y = s.h - 9.5 if y is None else y; s.text(xl, y, l, FL, fontweight='bold'); return s.text(xt, y, t, F, fontweight='medium') if t else None
    def save(s, name):
        s.f.savefig(os.path.join(HERE, name + '.pdf'), facecolor='white'); s.f.savefig(os.path.join(HERE, name + '.png'), dpi=600, facecolor='white'); return s.f
def bezier(p0, p1, bend=.5, n=48):
    t = np.linspace(0, 1, n)[:, None]; p0, p1 = np.array(p0, float), np.array(p1, float); d = p1 - p0; a, b = p0 + [d[0] * bend, 0], p1 - [d[0] * bend, 0]
    return (1 - t)**3 * p0 + 3 * (1 - t)**2 * t * a + 3 * (1 - t) * t**2 * b + t**3 * p1
def ribbon(ax, pts, c0, c1, lw=1., z=3, halo=0.):
    """curve with a colour gradient"""
    if halo: ax.plot(*pts.T, color='white', lw=lw + halo, zorder=z - .01, solid_capstyle='butt')
    s = np.stack([pts[:-1], pts[1:]], 1); t = np.linspace(0, 1, len(s))[:, None]; col = np.array(to_rgb(c0)) * (1 - t) + np.array(to_rgb(c1)) * t; s[:-1, 1] += (s[:-1, 1] - s[:-1, 0]) * .35
    ax.add_collection(LineCollection(s, colors=col, linewidths=lw, zorder=z, capstyle='butt'))
def box(ax, x, y, w, h, fc, ec='none', lw=.8, r=2., z=3, **k): p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z, **k); ax.add_patch(p); return p
def bar(ax, x, v, w, c, hatch=None, horizontal=False, z=3):
    """light bar with a dark edge line at its tip, so that the value is read at the line"""
    k = dict(fc=mix(c, .52), ec=mix(c, .15) if hatch else 'none', lw=0, hatch=hatch, zorder=z)
    ax.add_patch(Rectangle((min(0, v), x - w / 2), abs(v), w, **k) if horizontal else Rectangle((x - w / 2, min(0, v)), w, abs(v), **k))
    ax.plot([v, v] if horizontal else [x - w / 2, x + w / 2], [x - w / 2, x + w / 2] if horizontal else [v, v], color=c, lw=1.6, zorder=z + .5, solid_capstyle='butt')
