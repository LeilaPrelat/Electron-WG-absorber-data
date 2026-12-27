#!/usr/bin/env python3
"""
Fig. S3 (SI file FigS4.pdf): velocity dependence of the phase-matched guided mode.

Crossing of the electron line omega = q v with the lowest TM (m = 0) band of the
wire (a = 200 nm, eps = 12.25 + 1e-5 i) for v/c = 0.600 ... 0.950:
(a) normalized frequency a omega_WG/c, (b) normalized wave vector q_WG a.

Data: data/inputs/intersections_ImEps1e-05.txt (v/c, hbar omega_WG (eV), Re q a, Im q a, L_p (um))
Usage: python figures/FigS3.py [--recompute]
  --recompute: trace the band and the crossings again (~3 s,
               simulations/dispersion_vs_velocity.py) instead of reading the table
Output: figures/output/FigS3a.pdf, FigS3b.pdf
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plotstyle as ps  # noqa: E402
from constants import aux  # noqa: E402

a = 0.2   # um


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    ps.use_backend(args.show)
    import matplotlib.pyplot as plt

    path = ps.INPUTS / "intersections_ImEps1e-05.txt"
    if args.recompute:
        out = ps.OUT / "recomputed_data"
        subprocess.run([sys.executable, str(ROOT / "simulations" / "dispersion_vs_velocity.py"),
                        "--im-eps", "1e-5", "--out", str(out)], check=True)
        path = out / "intersections_ImEps1e-05.txt"
    beta, E, qa = np.loadtxt(path, comments="#")[:, :3].T
    omega_norm = E * a / aux
    print("Fig. S3")
    for b in (0.6, 0.7, 0.8, 0.95):
        i = np.argmin(np.abs(beta - b))
        print(f"  v/c = {beta[i]:.3f}: a omega_WG/c = {omega_norm[i]:.4f}, q_WG a = {qa[i]:.4f}")

    for name, y, ylabel in [("FigS3a", omega_norm, r"$a\omega_{\rm WG}/c$"), ("FigS3b", qa, r"$q_{\rm WG} a$")]:
        fig, ax = plt.subplots(figsize=[4.1, 3])
        ax.plot(beta, y, lw=1.5)
        ax.set_xlabel(r"Normalized velocity $v/c$", fontsize=ps.FONT, labelpad=ps.LABELPADX)
        ax.set_ylabel(ylabel, fontsize=ps.FONT, labelpad=ps.LABELPADY)
        ps.ticks(ax)
        ps.velocity_xticks(ax)
        if name == "FigS3a":
            ax.set_yticks([0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15], ["", "0.9", "", "1.0", "", "1.1", ""])
        ps.save(fig, name)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
