#!/usr/bin/env python3
"""
Fig. 3: waveguide-mediated enhancement N_WG/N_0 of small-particle excitation.

Particle: a_p = 20 nm (0.1 a), gamma_p = gamma_f, at z_p = 2 um; electron and wire as in Fig. 2
(Im eps = 1e-5).  Solid: numerical N_WG from Eq. (3) and numerical N_0; dashed: analytical
Eq. (4) and N_0 = 2 alpha c a_p omega_p / v^2.

(a) on resonance (omega_p = omega_WG) for particle-waveguide distances b_p = 1, 10, 20 nm
    (v/c = 0.938-0.942 omitted, as in Fig. 2).            data/Fig3a_bp{1,10,20}nm.txt
(b) b_p = 20 nm and detunings delta = |omega_p/omega_WG - 1| = 0, 1e-3, 2e-3; the numerical
    detuned curves are smoothed with a Savitzky-Golay filter (cubic, 230 and 160 points of 351)
    as in the paper.                                       data/Fig3b_delta{0,1e-3,2e-3}.txt
Columns of the tables: v/c | A | hbar omega_WG | hbar gamma_f | N_WG num | N_WG ana | N_0 num | N_0 ana

Size and labels: each axes box is that of the panels in figures/output/final_figures/Fig3_with_radiation_losses.svg
(229.1 x 167.2 pt, the original 4.1 x 3 in panel placed at 100 %), so import the panels at 100 %.  Uniform
fonts as in Fig. 2: text and numbers 13 pt (DejaVu Sans), math 16.3 pt (Computer Modern,
plotstyle.MATH_RATIO).  The inset of (a) and the panel letters are added in the svg.

Radiative damping: the tables include the particle's radiative reaction (gamma_rad =
(2/3)(omega_p a_p/c)^3 omega_p in Eq. (3), Eq. (4) and N_0).
Solid = numerical Eq. (3), dashed = analytical Eq. (4).

Usage: python figures/Fig3.py   (recomputation: simulations/absorption_vs_velocity.py)
Output: figures/output/Fig3a.pdf, Fig3b.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "figures"))
import plotstyle as ps  # noqa: E402
from Fig2 import beta_to_theta, labels, legend_overlap  # noqa: E402

BETA_TO_REMOVE = [0.938, 0.939, 0.940, 0.941, 0.942]
SMOOTH = {"1e-3": 230, "2e-3": 160}          # Savitzky-Golay windows of the detuned numerical curves
BOX = (229.1, 167.2)                         # axes box (pt) in figures/output/final_figures/Fig3_with_radiation_losses.svg
YLABEL = [r"$N_{\rm WG}/N_0$"]


def log_axis(ax, ticks, labels):
    from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter(labels))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10), numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="major", length=4, width=1, direction="in")
    ax.tick_params(axis="y", which="minor", length=2.5, width=0.8, direction="in")


def log_ticks(ax, lo, hi, labelled):
    """Major ticks every 10 below 100 and every 100 above, between lo and hi; only the values in
    `labelled` carry a label."""
    yt = [t for t in list(range(10, 100, 10)) + list(range(100, 5001, 100)) if lo <= t <= hi]
    log_axis(ax, yt, [f"{t}" if t in labelled else "" for t in yt])     # numbers in the text font


def clear_legend(fig, ax, leg, label):
    """Lower the bottom of the (log) y axis until the legend no longer reaches into any curve."""
    ax.set_yscale("log")                     # as in the final panel, before measuring
    lo, hi = ax.get_ylim()
    for _ in range(60):
        if legend_overlap(fig, ax, leg) <= 0:
            break
        lo *= 0.92
        ax.set_ylim(lo, hi)
    else:
        raise RuntimeError(f"{label}: legend still overlaps the curves")
    print(f"  {label}: y axis from {lo:.0f}, legend clear of the curves")
    return lo, hi


def new_panel(plt):
    fig, ax, _ = ps.boxed_axes(plt, *BOX, 1.0)
    return fig, ax


def report(label, beta, enh):
    i = int(np.argmax(enh))
    print(f"  {label}: max N_WG/N_0 = {enh[i]:.0f} at v/c = {beta[i]:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    ps.use_backend(args.show)
    import matplotlib.pyplot as plt
    from scipy.signal import savgol_filter
    plt.rcParams["mathtext.fontset"] = "cm"
    m = ps.math_size()

    f_theta = beta_to_theta()
    print("Fig. 3")

    # (a) particle-waveguide distance
    fig, ax = new_panel(plt)
    for k, bp in enumerate([1, 10, 20]):
        d = np.loadtxt(ps.DATA / f"Fig3a_bp{bp}nm.txt", comments="#")
        d = d[ps.mask_remove_values(d[:, 0], BETA_TO_REMOVE)]
        beta, enh_num, enh_ana = d[:, 0], d[:, 4] / d[:, 6], d[:, 5] / d[:, 7]
        ax.plot(beta, enh_num, "-", lw=1.5, color=ps.COLORS[k], label=f"{bp} nm")
        ax.plot(beta, enh_ana, "--", lw=1.5, color=ps.COLORS[k])
        report(f"(a) b_p = {bp:2d} nm", beta, enh_num)
    ps.velocity_xticks(ax)
    ax.set_ylim(1.1e2, 1.8e3)
    leg = ax.legend(loc="lower right", title="$b_p$", title_fontsize=m, fontsize=ps.FONT, markerscale=1,
                    labelspacing=0.05, handletextpad=0.3, handlelength=1.2, frameon=False, borderaxespad=0.3)
    lo, hi = clear_legend(fig, ax, leg, "(a)")
    log_ticks(ax, lo, hi, {200, 500, 1000, 1500})
    ps.ticks(ax)
    labels(fig, ax, ps.add_theta_axis(ax, f_theta), YLABEL)
    ps.save(fig, "Fig3a")

    # (b) detuning at b_p = 20 nm
    fig, ax = new_panel(plt)
    for k, (lab, delta) in enumerate([("0", 0), ("1e-3", 1e-3), ("2e-3", 2e-3)]):
        d = np.loadtxt(ps.DATA / f"Fig3b_delta{lab}.txt", comments="#")
        beta, enh_num, enh_ana = d[:, 0], d[:, 4] / d[:, 6], d[:, 5] / d[:, 7]
        if lab in SMOOTH:
            enh_num = savgol_filter(enh_num, window_length=SMOOTH[lab], polyorder=3)
        lb = r"$\delta=0$" if delta == 0 else fr"$\delta={ps.sci_notation_latex(delta)}$"
        ax.plot(beta[:-1], enh_num[:-1], "-", lw=1.5, color=ps.COLORS[k], label=lb)
        ax.plot(beta[:-1], enh_ana[:-1], "--", lw=1.5, color=ps.COLORS[k])
        report(f"(b) delta = {lab:4s}", beta, enh_num)
    ps.velocity_xticks(ax)
    leg = ax.legend(loc="lower right", fontsize=m, markerscale=1, labelspacing=0.05,
                    handletextpad=0.3, handlelength=1.2, frameon=False, borderaxespad=0.3)
    lo, hi = clear_legend(fig, ax, leg, "(b)")
    log_ticks(ax, lo, hi, {10, 50, 100, 500, 1000, 2000})
    ps.ticks(ax)
    labels(fig, ax, ps.add_theta_axis(ax, f_theta), YLABEL)
    ps.save(fig, "Fig3b")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
