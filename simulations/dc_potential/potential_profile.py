#!/usr/bin/env python3
"""
Regenerate data/inputs/potential_profile.txt: the DC potential V_DC(x, 0)/V0 on
the electron side of the gated wire (x/a from 1 to 61, y = 0), used for every
turning point and trajectory in the paper (Fig. 1c, Figs. 1-3, S4).

Geometry of the paper: gate at a surface-to-gate distance d = a, i.e. D/a = 1 + d/a = 2
from the wire axis.  Procedure (SI Sec. S6):
  * surface charge from the BEM solver b.cpp (mirror image kernel) for D/a = 2, N = 200;
  * potential of that charge plus its mirror image across the same gate plane
    (src/trajectory.py, potential_from_density);
  * normalized analytically (V = V0 on the wire is the condition solved by b.cpp).
The result is compared with the exact potential of a wire in front of a plane
(src/trajectory.py, wire_plane_potential).  The profile reaches x = 61a, the end of
every trajectory, so the trajectories need no extrapolation.

Usage (from the repository root):
    python simulations/dc_potential/potential_profile.py            # writes simulations/output/
    python simulations/dc_potential/potential_profile.py --check    # compare with data/inputs/
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from trajectory import potential_from_density, run_bem, wire_plane_potential  # noqa: E402

D_OVER_A = 1.0                  # surface-to-gate distance d/a of the paper
ETA = 1.0 + D_OVER_A            # axis-to-gate distance D/a (input of b.cpp)
N = 200                         # boundary elements on half of the wire
X_NEAR, NX_NEAR = 4.0, 1501      # x/a = 1 .. 4: spacing 2e-3 a, as in the earlier table
X_MAX, DX_FAR = 61.0, 0.01        # x/a = 4 .. 61: spacing 1e-2 a.  The trajectories run to x - a = 60a,
                                  # so that the tau window of steps 3-4 can be converged (Dec 2026);
                                  # the earlier table stopped at x = 4a.


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with data/inputs/potential_profile.txt")
    args = ap.parse_args()

    theta_vals, density = run_bem(ETA, N)
    x_far = np.arange(X_NEAR + DX_FAR, X_MAX + DX_FAR / 2, DX_FAR)
    x_vals = np.concatenate([np.linspace(1.0, X_NEAR, NX_NEAR), x_far])
    V = -np.array([potential_from_density(x, 0.0, theta_vals, density, ETA) for x in x_vals])
    # stored as -V_DC/V0 (-1 on the wire), the sign convention of the earlier table

    exact = -wire_plane_potential(x_vals, 0.0, ETA)
    far = x_vals >= 1.05                       # the midpoint sum is less accurate within one element of the wire
    print(f"d/a = {D_OVER_A:g} (D/a = {ETA:g}), N = {N}: max |V_BEM - V_exact|/V0 = {np.max(np.abs(V - exact)[far]):.2e}"
          f" for x >= 1.05a, {np.max(np.abs(V - exact)):.2e} for all x; "
          f"V(b)/V0 at b = 0.35a: {-np.interp(1.35, x_vals, V):.5f} (exact {-np.interp(1.35, x_vals, exact):.5f})")

    out = ROOT / "simulations" / "output"
    out.mkdir(parents=True, exist_ok=True)
    fn = out / "potential_profile.txt"
    np.savetxt(fn, np.transpose([x_vals, V]), delimiter=" ", fmt="%.10f",
               header=f"x/a V/V0 at y/a = 0.00; d/a = {D_OVER_A:g} (D/a = {ETA:g}), BEM N = {N}, mirror image kernel")
    print("wrote", fn)

    if args.check:
        ref = np.loadtxt(ROOT / "data" / "inputs" / "potential_profile.txt", skiprows=1)
        new = np.loadtxt(fn, skiprows=1)
        if ref.shape != new.shape:
            print(f"data/inputs/potential_profile.txt has shape {ref.shape}, the new table {new.shape}: not comparable")
        else:
            print("max |difference| with data/inputs/potential_profile.txt: %.3e" % np.max(np.abs(ref - new)))


if __name__ == "__main__":
    main()
