"""Plot style and small helpers shared by the figure scripts (same settings as the paper panels)."""
from pathlib import Path

import matplotlib
import numpy as np
from scipy.signal import savgol_filter

FONT = 13          # tamletra / tamnum in the original scripts
PAD = 2.5
LABELPADX = 2
LABELPADY = 3
DPI = 500
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
          '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INPUTS = DATA / "inputs"
OUT = ROOT / "figures" / "output"


def use_backend(show):
    """Non-interactive backend unless --show is requested."""
    if not show:
        matplotlib.use("Agg")


def ticks(ax, length=2):
    ax.tick_params(labelsize=FONT, length=length, width=1, direction="in", which="both", pad=PAD)


def velocity_xticks(ax):
    ax.set_xticks(np.arange(0.6, 0.95 + 0.05, 0.05))
    ax.set_xticklabels(["0.6", "", "0.7", "", "0.8", "", "0.9", ""])


def add_theta_axis(ax, f_beta_to_theta):
    """Upper axis with the incidence angle theta(v) that keeps b/a = 0.1 at V0 = 0.2 V/beta^2
    (earlier version of the figures: the same angles to 0.3 %)."""
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    locs = np.linspace(ax.get_xlim()[0], ax.get_xlim()[1], 6)
    ax2.set_xticks(locs)
    ax2.set_xticklabels([f"{f_beta_to_theta(x):.1f}" for x in locs])
    ax2.set_xlabel(r"Incident angle $\theta$ (mrad)", fontsize=FONT, labelpad=LABELPADY)
    ax2.tick_params(labelsize=FONT, length=2, width=1, direction="in", which="both", pad=PAD)
    return ax2


def sci_notation_latex(x):
    exp = int(np.floor(np.log10(abs(x))))
    coeff = x / 10**exp
    if np.isclose(coeff, 1.0):
        return rf'10^{{{exp}}}'
    coeff_str = f'{coeff:.0f}' if np.isclose(coeff, round(coeff)) else f'{coeff:.1f}'
    return rf'{coeff_str}\times 10^{{{exp}}}'


def mask_remove_values(x, values_to_remove, atol=1e-5):
    """Boolean mask that drops the velocities listed in values_to_remove."""
    values_to_remove = np.atleast_1d(values_to_remove).astype(float)
    if values_to_remove.size == 0:
        return np.ones(len(x), bool)
    return ~np.any(np.isclose(np.asarray(x)[:, None], values_to_remove[None, :], atol=atol), axis=1)


def smooth_y_for_plot_safe(y, window=21, poly=3, keep_edges=8):
    """Savitzky-Golay smoothing of the interior points only, keeping keep_edges raw points at each end (Figs. 2, S4)."""
    y = np.asarray(y, dtype=float).copy()
    n = len(y)
    if n < 2 * keep_edges + 5:
        return y
    y_smooth = y.copy()
    y_mid = y[keep_edges:n - keep_edges]
    w = min(window, len(y_mid))
    if w % 2 == 0:
        w -= 1
    if w <= poly:
        return y
    y_smooth[keep_edges:n - keep_edges] = savgol_filter(y_mid, window_length=w, polyorder=poly, mode='interp')
    return y_smooth


# Fonts are uniform within a figure: one size for all text (DejaVu Sans: tick labels, words of the labels,
# legends) and one for all math (Computer Modern), MATH_RATIO times larger, so that the lowercase letters of
# both have the same height (x-height 0.431 em in Computer Modern, 0.547 em in DejaVu Sans).  The ratio is
# that of the LaTeX snippets of the earlier Fig. 1 (17.8 pt math with 14.2 pt text, panels b and d).
MATH_RATIO = 17.8 / 14.2


def math_size(font=FONT):
    return MATH_RATIO * font


def mixed_label(fig, ax, parts, side, labelpad, font=FONT, math_pt=None, tick_axis=None):
    """Axis label made of text parts (DejaVu Sans, `font`) and math parts ('$...$', Computer Modern,
    `math_pt`, default MATH_RATIO x font; needs rcParams["mathtext.fontset"] = "cm") on a common baseline,
    one space apart.  A part can also be (string, size).  side: 'bottom', 'top', 'left' or 'right' (labels on the left and right
    read upwards).  The label is placed labelpad (pt) away from the tick labels of tick_axis (default ax)
    and centred on the axes, as matplotlib places its own labels.  Call it when the ticks are final."""
    from matplotlib import transforms as mtransforms
    math_pt = math_size(font) if math_pt is None else math_pt
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    rot = 0 if side in ("bottom", "top") else 90
    # positions in figure fraction (not inches: bbox_inches="tight" crops by moving transFigure)
    Wpx, Hpx = fig.bbox.width, fig.bbox.height
    texts = []
    for p in parts:
        txt, size = p if isinstance(p, tuple) else (p, math_pt if p.startswith("$") else font)
        texts.append(fig.text(0, 0, txt, fontsize=size, rotation=rot, rotation_mode="anchor", ha="left",
                              va="baseline", transform=fig.transFigure))
    gap = 0.318 * font / 72 * fig.dpi              # width of a space of DejaVu Sans (pixels)
    u = 0.0
    for t in texts:                                # lay the parts out along the baseline
        t.set_position((u / Wpx, 0.0) if rot == 0 else (0.0, u / Hpx))
        e = t.get_window_extent(r)
        u += (e.width if rot == 0 else e.height) + gap
    lab = mtransforms.Bbox.union([t.get_window_extent(r) for t in texts])
    box = ax.get_window_extent(r)
    owner = tick_axis or ax
    axis = owner.xaxis if rot == 0 else owner.yaxis
    ticks = [t.get_window_extent(r) for t in axis.get_ticklabels() if t.get_visible() and t.get_text()]
    pad = labelpad / 72 * fig.dpi
    if rot == 0:
        dx = box.x0 + box.width / 2 - (lab.x0 + lab.width / 2)
        if side == "bottom":
            dy = min([box.y0] + [b.y0 for b in ticks]) - pad - lab.y1
        else:
            dy = max([box.y1] + [b.y1 for b in ticks]) + pad - lab.y0
    else:
        dy = box.y0 + box.height / 2 - (lab.y0 + lab.height / 2)
        if side == "left":
            dx = min([box.x0] + [b.x0 for b in ticks]) - pad - lab.x1
        else:
            dx = max([box.x1] + [b.x1 for b in ticks]) + pad - lab.x0
    for t in texts:
        x, y = t.get_position()
        t.set_position((x + dx / Wpx, y + dy / Hpx))
    return texts


class Scaled:
    """Sizes of the original 13 pt panels (fonts, tick marks, lines, pads) multiplied by the scale s that
    the panel has in the assembled figure, so the panel can be imported at 100 %."""

    def __init__(self, s, tick_length=2.0, tick_width=1.0):
        self.s = s
        self.font = FONT * s
        self.math = math_size(self.font)
        self.pad = PAD * s
        self.labelpad = 4.0 * s
        self.tick_length = tick_length * s
        self.tick_width = tick_width * s

    def ticks(self, ax):
        ax.tick_params(labelsize=self.font, length=self.tick_length, width=self.tick_width,
                       direction="in", which="both", pad=self.pad)
        for sp in ax.spines.values():
            sp.set_linewidth(0.8 * self.s)

    def label(self, fig, ax, parts, side, tick_axis=None):
        return mixed_label(fig, ax, parts, side, self.labelpad, font=self.font, math_pt=self.math,
                           tick_axis=tick_axis)


def boxed_axes(plt, w, h, s, **tick):
    """Figure with one axes box of w x h pt (spine to spine; the margins are cropped on saving), and the
    Scaled style of scale s.  The default 13 pt axes box of figsize (W, H) in inches is
    0.775 W x 0.77 H (x 72 pt)."""
    m = 90.0
    W, H = (w + 2 * m) / 72, (h + 2 * m) / 72
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([m / 72 / W, m / 72 / H, w / 72 / W, h / 72 / H])
    return fig, ax, Scaled(s, **tick)


def save(fig, name, out=OUT, pad_inches=0.03):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=pad_inches, dpi=DPI)
    print(f"  wrote {out / name}.pdf/.png")
