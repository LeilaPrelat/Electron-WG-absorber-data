#!/usr/bin/env python3
"""
Step 2 of the velocity scans (Figs. 2, 3, S4): incidence angle and bent
trajectory for every electron velocity v/c = 0.600, 0.601, ..., 0.950, with the
turning point fixed at b = 0.1 a = 20 nm and the gate voltage V0 = 0.2 V/beta^2 (0.556 V at
v/c = 0.6, 0.408 V at 0.7, 0.222 V at 0.95).  At b = 20 nm a
fixed V0 = 0.2 V would not work: the image force would exceed the gate force for v/c < 0.89.

For each v/c (original scripts turning_point_from_potential_vs_beta.py and
electron_trajectory_vs_beta.py):
  1. V0(theta) curve that puts the turning point at b (SI Eq. S29), on 1000 angles in
     [0.01, 2.5] mrad (stored with 10 decimals, as in the original files);
  2. theta = grid angle whose V0 is closest to 0.2 V/beta^2;
  3. trajectory x(t) from SI Eq. (S28) (src/trajectory.py).
Outputs (in --out, default simulations/output/trajectories[_image_force]/):
  theta_vs_velocity.txt               v/c, E_e (keV), theta (mrad), V0 actually used (V)
  trajectory_beta{v/c:.3f}.txt        t (s), x/a (from the wire axis)
The trajectories (351 files, 50 MB) are not stored in the repository; the
theta table is (data/inputs/theta_vs_velocity*.txt).

Usage (from the repository root, ~3 s):
    python simulations/trajectories_vs_velocity.py [--image-force] [--check]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from constants import beta_to_keV  # noqa: E402
from trajectory import (V0_theta_curve, load_potential_profile, theta_for_V0,  # noqa: E402
                        trajectory_xt)

A_NM = 200            # wire radius (nm)
B_NORM_A = 0.1        # turning point b/a (20 nm)
V0_REF = 0.2          # gate voltage V0 = V0_REF/beta^2 (V)


def v0_target(beta):
    return V0_REF / beta**2
X_MAX_SURF = 60.0     # trajectories run from b to x - a = 60a, so that steps 3-4 can converge their
                      # tau window (ppa_field.converged_tau_window); the earlier ones stopped at 3a
BETAS = np.arange(0.6, 0.95 + 0.001, 0.001)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-force", action="store_true", help="include the image potential (Fig. S4)")
    ap.add_argument("--out", type=Path, default=None, help="output folder")
    ap.add_argument("--check", action="store_true", help="compare the theta table with data/inputs/")
    args = ap.parse_args()

    tag = "_image_force" if args.image_force else ""
    out = args.out or ROOT / "simulations" / "output" / f"trajectories{tag}"
    out.mkdir(parents=True, exist_ok=True)

    _, _, V_interp = load_potential_profile(ROOT / "data" / "inputs" / "potential_profile.txt")
    V_norm_at_b = V_interp(1 + B_NORM_A)

    summary = []
    for beta in BETAS:
        V0_curve, theta_curve = V0_theta_curve(beta, V_norm_at_b, B_NORM_A * A_NM, image_force=args.image_force)
        # the original code wrote the curve with fmt="%.10f" and read it back
        V0_curve = np.array([float(f"{v:.10f}") for v in V0_curve])
        theta_curve = np.array([float(f"{t:.10f}") for t in theta_curve])
        V0_target = v0_target(beta)
        if not (V0_curve.min() <= V0_target <= V0_curve.max()):
            print(f"V0 = {V0_target} V out of reach for v/c = {beta:.3f}")
            continue
        theta_mrad, V0_actual = theta_for_V0(V0_curve, theta_curve, V0_target)
        summary.append([beta, beta_to_keV(beta), theta_mrad, V0_actual])
        t, x = trajectory_xt(beta, theta_mrad, B_NORM_A, V_interp, A_NM, X_MAX_SURF,
                             image_force=args.image_force)
        np.savetxt(out / f"trajectory_beta{beta:.3f}.txt", np.transpose([t, x]), fmt=["%.12e", "%.12f"],
                   header=f"t (s)  x/a   v/c = {beta:.3f}, theta = {theta_mrad:.6f} mrad, V0 = {V0_actual:.6f} V, b/a = {B_NORM_A}")

    header = ("Summary: Incident Angle vs Beta for Fixed Voltage\n"
              f"Parameters: V0_target={V0_REF}V/beta^2, R={A_NM}nm, b={B_NORM_A * A_NM}nm, d/a=1 (corrected electrostatics)"
              f"{', with image force' if args.image_force else ''}\n"
              f"{'beta':<12} {'Ee_keV':<15} {'theta_mrad':<15} {'V0_actual':<15}")
    fn = out / "theta_vs_velocity.txt"
    np.savetxt(fn, summary, fmt="%.8e", delimiter="\t", header=header)
    print(f"wrote {fn} and {len(summary)} trajectories")

    if args.check:
        ref = np.loadtxt(ROOT / "data" / "inputs" / f"theta_vs_velocity{tag}.txt")
        new = np.loadtxt(fn)
        print("max |difference| with data/inputs/theta_vs_velocity%s.txt: %.3e" % (tag, np.max(np.abs(ref - new))))


if __name__ == "__main__":
    main()
