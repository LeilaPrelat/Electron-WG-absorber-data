#!/usr/bin/env python3
"""
Fig. S2 (SI file FigS2.pdf): contributions of the azimuthal orders m = 0-3 to the
induced-field intensity near omega_WG, for the parameters of Fig. 1(d)
(r_obs = (a, 0, 2 um), v/c = 0.7, Im eps = 1e-5, bent trajectory of Fig. 1).

Each curve is |E_m|^2 (a omega_WG)^2 (V^2) of the order +m alone (the -m order has the same intensity),
computed with the full
4x4 scattering coefficients (pole terms + non-pole remainder) on the energy window of m = 0.
Size and labels: the axes box is that of the panel in figures/output/final_figures/FigS2.svg
(251.8 x 183.6 pt, scale 1.10 of the original 4.1 x 3 in panel), so import it at 100 %.  Uniform fonts:
text 14.4 pt (DejaVu Sans), math 18.0 pt (Computer Modern, plotstyle.MATH_RATIO).  The "m = 0" and
"m > 0" annotations, added in Inkscape in the earlier version, are drawn here.

Data: data/FigS2_m{0,1,2,3}.txt (hbar omega (eV), Re/Im E_R, E_phi, E_z in V s/m)
Recomputation (~2 min): python simulations/higher_orders/spectra_m_orders.py
  (writes the same tables, *_window_m0_* files, to simulations/output/higher_orders/)
Usage: python figures/FigS2.py [--data DIR]   (DIR: other FigS2_m{0..3}.txt tables, default data/)
Output: figures/output/FigS2.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plotstyle as ps  # noqa: E402
from constants import hb  # noqa: E402

a_m = 200e-9
E0_REF = 1.08239            # hbar omega_WG of m = 0 (eV), centre of the window
DELTA_E = 0.01              # half width of the computed window (eV)
DELTA_E_PLOT = 0.2 * DELTA_E
BOX = (251.8, 183.6)        # axes box (pt) in figures/output/final_figures/FigS2.svg
SCALE = BOX[1] / (0.77 * 3 * 72)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ps.DATA, help="folder with FigS2_m{0..3}.txt (default data/)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    ps.use_backend(args.show)
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"

    E, Esq = None, {}
    for m in range(4):
        d = np.loadtxt(args.data / f"FigS2_m{m}.txt", comments="#")
        E = d[:, 0]
        Esq[m] = (d[:, 1]**2 + d[:, 2]**2 + d[:, 3]**2 + d[:, 4]**2 + d[:, 5]**2 + d[:, 6]**2) * (a_m * E0_REF / hb)**2
    x = E / E0_REF
    near = np.abs(E - E0_REF) <= DELTA_E_PLOT
    print("Fig. S2")
    for m in range(1, 4):
        print(f"  m = {m}: max |E_m|^2/|E_0|^2 = {np.max(Esq[m][near] / Esq[0][near]):.1e} in the plotted range, "
              f"{np.max(Esq[m] / Esq[0]):.1e} over +-{DELTA_E * 1e3:.0f} meV")

    colors = {m: plt.cm.plasma(0.8 * m / 3) for m in range(4)}
    fig, ax, st = ps.boxed_axes(plt, *BOX, SCALE)
    for m in range(4):
        ax.plot(x, Esq[m], "-." if m == 3 else "-", lw=(2 if m != 3 else 1.5) * st.s, color=colors[m],
                label=f"$m = {m}$")
    ax.set_xlim([1 - DELTA_E_PLOT / E0_REF, 1 + DELTA_E_PLOT / E0_REF])
    st.ticks(ax)
    ax.set_xticks([0.999, 1.0, 1.001])
    ax.set_xticklabels(["0.999", "1.000", "1.001"])
    # annotations of the figure: m = 0 at the right flank, m > 0 on the curves near 0
    ymax = Esq[0][near].max()
    xr = x[near][np.argmin(np.abs(Esq[0][near] - 0.8 * ymax) + 1e9 * (x[near] < 1))]
    arrow = dict(arrowstyle="-|>", lw=0.8 * st.s, color="k", mutation_scale=10 * st.s,
                 shrinkA=2, shrinkB=1)
    ax.annotate("$m = 0$", xy=(xr, 0.8 * ymax), xytext=(xr + 2.6e-4, 0.8 * ymax), fontsize=st.math,
                va="center", ha="left", arrowprops=arrow)
    ax.annotate("$m > 0$", xy=(0.99955, 0.01 * ymax), xytext=(0.99945, 0.17 * ymax), fontsize=st.math,
                va="bottom", ha="left", arrowprops=arrow)
    st.label(fig, ax, ["Photon frequency", r"$\omega/\omega_{\rm WG}$"], "bottom")
    st.label(fig, ax, [r"$|\mathbf{E}^{\rm ind}|^2\times(a\omega_{\rm WG})^2\ ({\rm V}^2)$"], "left")
    ps.save(fig, "FigS2")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
