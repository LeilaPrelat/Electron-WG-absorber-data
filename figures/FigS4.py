#!/usr/bin/env python3
"""
Fig. S4: effect of the image force on the guided-field linewidth (a) and spectral weight (b), i.e. the
quantities of Fig. 2(a, b), versus electron velocity.

Solid: without image force (data/Fig2_ImEps*.txt, the curves of Fig. 2).
Dashed: with the image potential e/(4 gamma (x - a)) in the trajectory, for the same b = 0.1 a and
V0 = 0.2 V/beta^2, a = 200 nm (data/FigS4_image_force_ImEps*.txt).
Both at R_obs = 1.001 a; same smoothing and omitted velocities as Fig. 2; Im(eps) = 1e-5, 1e-4, 1e-3, 3e-3.
The upper axis is the angle without image force (with it, the angle is 1.3-1.9 % smaller).
(b) is the spectral weight A a^2 omega_WG of Eq. (2), as in Fig. 2(b).
The legend is only in (a), below the curves.

Axes box and uniform fonts as in Fig. 3: text 13 pt (DejaVu Sans), math 16.3 pt (Computer Modern).

Usage: python figures/FigS4.py      (recomputation: simulations/field_fits_vs_velocity.py --image-force)
Output: figures/output/FigS4a.pdf, FigS4b.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from Fig2 import LABEL, LABEL_S, LABEL_W, beta_to_theta, curves, labels, legend_overlap, setup  # noqa: E402

import plotstyle as ps  # noqa: E402  (src/ is on sys.path after importing Fig2)

IM_EPS = [1e-5, 1e-4, 1e-3, 3e-3]
BOX = (229.1, 167.2)        # axes box (pt), as Fig. 3


def add_legends(fig, ax):
    """Line styles (bottom row) and, above them, Im{eps} in 2 rows x 3 columns (first cell: the symbol)."""
    from matplotlib.lines import Line2D
    kw = dict(frameon=False, handletextpad=0.25, columnspacing=0.6, borderpad=0.1, labelspacing=0.1)
    styles = [Line2D([], [], color="black", lw=1.5, ls="-", label="without"),
              Line2D([], [], color="black", lw=1.5, ls="--", label="with image force")]
    low = ax.legend(handles=styles, loc="lower center", ncol=2, fontsize=ps.FONT, handlelength=1.5,
                    borderaxespad=0.2, **kw)
    ax.add_artist(low)
    fig.canvas.draw()
    top = low.get_window_extent().transformed(ax.transAxes.inverted()).y1
    cells = [Line2D([], [], ls="none", label=r"$\mathrm{Im}\{\epsilon\}$")] + [
        Line2D([], [], color=ps.COLORS[k], lw=1.5, label=f"${ps.sci_notation_latex(im)}$")
        for k, im in enumerate(IM_EPS)] + [Line2D([], [], ls="none", label=" ")]
    order = [0, 5, 1, 2, 3, 4]                          # filled column by column
    high = ax.legend(handles=[cells[i] for i in order], loc="lower center", bbox_to_anchor=(0.5, top), ncol=3,
                     fontsize=ps.math_size(), handlelength=0.9, borderaxespad=0, **kw)
    for leg in (low, high):
        gap = -legend_overlap(fig, ax, leg)
        w = leg.get_window_extent().width / ax.get_window_extent().width
        print(f"  (a) legend: gap to the curves {gap:.3f}, width {w:.0%} of the axes"
              + ("  WARNING" if gap <= 0 or w > 1 else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    ps.use_backend(args.show)
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"

    f_theta = beta_to_theta()
    fig_w, ax_w, _ = ps.boxed_axes(plt, *BOX, 1.0)
    fig_s, ax_s, _ = ps.boxed_axes(plt, *BOX, 1.0)
    print("Fig. S4 (ratios with/without image force)")
    for k, im in enumerate(IM_EPS):
        b0, w0, _, s0, _ = curves(ps.DATA / f"Fig2_ImEps{LABEL[im]}.txt")
        b1, w1, _, s1, _ = curves(ps.DATA / f"FigS4_image_force_ImEps{LABEL[im]}.txt")
        assert np.array_equal(b0, b1)
        for ax, y0, y1 in ((ax_w, w0, w1), (ax_s, s0, s1)):
            ax.plot(b0, y0, "-", lw=1.5, color=ps.COLORS[k])
            ax.plot(b1, y1, "--", lw=1.5, color=ps.COLORS[k])
        i7, rw, rs = np.argmin(np.abs(b0 - 0.7)), w1 / w0, s1 / s0
        print(f"  Im eps = {im:g}: linewidth {rw.min():.2f}-{rw.max():.2f} ({rw[i7]:.2f} at v/c = 0.7), "
              f"spectral weight {rs.min():.2f}-{rs.max():.2f} ({rs[i7]:.2f})")
    ax_w.set_ylim(bottom=0)                             # room for the legend below the curves
    for fig, ax, ylabel in ((fig_w, ax_w, LABEL_W), (fig_s, ax_s, LABEL_S)):
        setup(ax)
        labels(fig, ax, ps.add_theta_axis(ax, f_theta), ylabel)
    add_legends(fig_w, ax_w)
    ps.save(fig_w, "FigS4a")
    ps.save(fig_s, "FigS4b")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
