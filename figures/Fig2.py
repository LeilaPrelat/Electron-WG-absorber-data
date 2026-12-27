#!/usr/bin/env python3
"""
Fig. 2: velocity dependence of the guided-field linewidth and intensity.

For each Im(eps) in {1e-5, 1e-4, 1e-3, 3e-3, 5e-3} and v/c = 0.600 ... 0.950 the
field spectrum |E^ind(r_obs, omega)|^2 at r_obs = (1.001 a, 0, 2 um) was fitted to a
Lorentzian with fixed peak and centre (simulations/field_fits_vs_velocity.py).
The upper axis gives the incidence angle that keeps b/a = 0.1 at V0 = 0.2 V/beta^2.

Panels
------
(a) gamma_f/omega_WG x 10^3 = 2 w / (hbar omega_WG)
(b) spectral weight a^2 omega_WG A (V^2) with A = |E^ind|^2_max gamma_f/2 of Eq. (2), the quantity that
    enters Eq. (4).
All curves are smoothed with a Savitzky-Golay filter (21 points, cubic, 8 raw points
kept at each end) and v/c = 0.938-0.942 are omitted, as in the paper.
Size as in the assembled figure (figures/output/final_figures/Fig2.svg, panels at 100 %).  Uniform
fonts: all text and numbers (tick labels, legend values) in DejaVu Sans at 13 pt, all math symbols in
Computer Modern at 16.3 pt (plotstyle.MATH_RATIO).

Data: data/Fig2_ImEps*.txt (v/c, peak |E|^2 ((V s/m)^2), hbar omega_WG (eV), half width w (eV)),
      data/inputs/theta_vs_velocity.txt (upper axis)
Usage: python figures/Fig2.py          (recomputation: simulations/field_fits_vs_velocity.py)
Output: figures/output/Fig2a.pdf, Fig2b_spectral_weight.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plotstyle as ps  # noqa: E402

a_m = 200e-9
IM_EPS = [1e-5, 1e-4, 1e-3, 3e-3, 5e-3]
LABEL = {1e-5: "1e-05", 1e-4: "1e-04", 1e-3: "1e-03", 3e-3: "3e-03", 5e-3: "5e-03"}
BETA_TO_REMOVE = [0.938, 0.939, 0.940, 0.941, 0.942]


def beta_to_theta(image_force=False):
    """Incidence angle (mrad) versus v/c for the upper axes.  Inside the table (0.6 <= v/c <= 0.95) it is
    interpolated; outside (the edge ticks of the axis) it follows the turning-point relation, SI Eq. (S29)
    without image force and V0 = 0.2 V/beta^2, which agrees with the table to 0.05 % inside (a linear
    extrapolation of the table would be 3.6 % low at the right edge)."""
    from scipy.interpolate import interp1d
    name = "theta_vs_velocity_image_force.txt" if image_force else "theta_vs_velocity.txt"
    m = np.loadtxt(ps.INPUTS / name, comments="#")
    f = interp1d(m[:, 0], m[:, 2], kind='linear', fill_value="extrapolate")
    if image_force:
        return f
    from trajectory import C0_of, load_potential_profile
    _, _, V_interp = load_potential_profile(ps.INPUTS / "potential_profile.txt")
    v_norm = float(V_interp(1.1))                      # |V^DC(a+b)|/V0 at b = 0.1 a
    lo, hi = m[0, 0], m[-1, 0]

    def theta(beta):
        beta = np.asarray(beta, dtype=float)
        rel = np.arcsin(np.sqrt(v_norm * (0.2 / beta**2) / (C0_of(beta) * beta**2))) * 1e3
        out = np.where((beta >= lo) & (beta <= hi), f(np.clip(beta, lo, hi)), rel)
        return out if out.ndim else float(out)
    return theta


def curves(path):
    """Plotted quantities: v/c, gamma_f/omega_WG x 1e3, peak intensity (V^2), spectral weight (V^2), raw table."""
    from constants import hb
    d = np.loadtxt(path, delimiter='\t', comments="#")
    d = d[ps.mask_remove_values(d[:, 0], BETA_TO_REMOVE)]
    beta, peak, E_WG, w = d[:, :4].T       # a 5th column (tau window) is ignored
    width = ps.smooth_y_for_plot_safe(2 * w * 1e3, window=21, poly=3, keep_edges=8) / E_WG
    amp = ps.smooth_y_for_plot_safe(peak, window=21, poly=3, keep_edges=8) * (a_m * E_WG / hb)**2
    weight = ps.smooth_y_for_plot_safe(peak * (w / hb) * (E_WG / hb) * a_m**2, window=21, poly=3, keep_edges=8)
    return beta, width, amp, weight, d


def setup(ax):
    ps.velocity_xticks(ax)
    ps.ticks(ax)


def labels(fig, ax, ax_top, ylabel):
    """Axis labels as in the paper (plotstyle.mixed_label); the default labelpad of matplotlib (4 pt) for
    the lower and left axes, LABELPADY for the angle axis."""
    ax_top.set_xlabel("")
    ps.mixed_label(fig, ax, ["Normalized velocity", "$v/c$"], "bottom", 4.0)
    ps.mixed_label(fig, ax, ylabel, "left", 4.0)
    ps.mixed_label(fig, ax, ["Incident angle", r"$\theta$", "(mrad)"], "top", ps.LABELPADY, tick_axis=ax_top)


def legend_overlap(fig, ax, leg):
    """Largest height (data units) by which the legend box reaches into a curve in its x range (<= 0: clear)."""
    fig.canvas.draw()
    box = leg.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    return max(box.y1 - y[(x >= box.x0) & (x <= box.x1)].min(initial=np.inf)
               for x, y in (ln.get_data() for ln in ax.get_lines()))


LABEL_W = ["Linewidth", r"$\gamma_f/\omega_{\rm WG}\times10^3$"]
LABEL_S = ["Spectral weight", r"$\mathcal{A}\times a^2\omega_{\rm WG}\ ({\rm V}^2)$"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    ps.use_backend(args.show)
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"          # math in Computer Modern, as in the paper
    from constants import hb

    f_theta = beta_to_theta()
    fig_w, ax_w = plt.subplots(figsize=[4.1, 3])
    fig_s, ax_s = plt.subplots(figsize=[4.1, 3])
    print("Fig. 2")
    for im in IM_EPS:
        beta, width, amp, weight, d = curves(ps.DATA / f"Fig2_ImEps{LABEL[im]}.txt")
        lab = fr'${ps.sci_notation_latex(im)}$'          # Im{eps} is the first cell of the legend
        ax_w.plot(beta, width, lw=1.5, label=lab)
        ax_s.plot(beta, weight, lw=1.5, label=lab)
        i7 = np.argmin(np.abs(beta - 0.7))
        A_eq2 = d[i7, 1] * (2 * d[i7, 3] / hb) / 2 * (d[i7, 2] / hb) * a_m**2   # peak x gamma_f/2 x a^2 omega_WG
        print(f"  Im eps = {im:g}: min gamma_f/omega_WG = {width.min():.3f}e-3 at v/c = {beta[np.argmin(width)]:.3f}; "
              f"max amplitude = {amp.max():.1f} V^2 at v/c = {beta[np.argmax(amp)]:.3f}; "
              f"at v/c = 0.7 plotted {amp[i7]:.1f} V^2 vs A a^2 omega_WG of Eq. (2) = {A_eq2:.3g} V^2; "
              f"max spectral weight = {weight.max() * 1e2:.2f}e-2 V^2 at v/c = {beta[np.argmax(weight)]:.3f}")
    for ax in (ax_w, ax_s):
        setup(ax)
    # the corrected linewidths have a minimum in the middle and no rise at high v, so the earlier legend
    # (upper left, one column) would cover them: axis from 0 and the legend below the curves, in math like
    # the labels, as a grid of 2 rows x 3 columns read column by column:  Im{eps}  10^-4  3x10^-3
    #                                                                     10^-5    10^-3  5x10^-3
    # (read row by row, the two wide entries fall in different columns and the legend is 7 % wider
    # than the axes)
    ax_w.set_ylim(bottom=0)
    from matplotlib.lines import Line2D
    h, lab = ax_w.get_legend_handles_labels()
    h = [Line2D([], [], linestyle="none")] + h                 # no line for the Im{eps} cell
    lab = [r"$\mathrm{Im}\{\epsilon\}$"] + lab
    leg = ax_w.legend(h, lab, loc="lower center", ncol=3,           # the legend fills columns top to bottom
                      fontsize=ps.math_size(), frameon=False, labelspacing=0.1, handletextpad=0.25,
                      handlelength=0.9, columnspacing=0.6, borderpad=0.2, borderaxespad=0.2)
    fig_w.canvas.draw()
    r = fig_w.canvas.get_renderer()
    lw, aw = leg.get_window_extent(r).width, ax_w.get_window_extent(r).width
    print(f"  (a) legend width {lw / aw:.0%} of the axes width" + ("  WARNING: wider than the axes" if lw > aw else ""))
    gap = -legend_overlap(fig_w, ax_w, leg)
    print(f"  (a) gap between the legend and the lowest curve above it: {gap:.3f} (x 1e-3)"
          + ("  WARNING: they touch" if gap <= 0 else ""))
    for fig, ax, ylabel in ((fig_w, ax_w, LABEL_W), (fig_s, ax_s, LABEL_S)):
        labels(fig, ax, ps.add_theta_axis(ax, f_theta), ylabel)
    ps.save(fig_w, "Fig2a")
    ps.save(fig_s, "Fig2b_spectral_weight")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
