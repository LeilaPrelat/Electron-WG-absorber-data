#!/usr/bin/env python3
"""
Step 3 of the velocity scans: Lorentzian fit of the guided-field spectrum versus
electron velocity (Fig. 2; with --image-force, the dashed curves of Fig. S4).
Original script: plot_field_with_different_fits_vs_beta.py.

For every v/c of data/inputs/intersections_ImEps*.txt:
  * bent trajectory of step 2 (b/a = 0.1, V0 = 0.2 V/beta^2);
  * tau window [-T, T] chosen for each velocity by ppa_field.converged_tau_window (the coupling
    factor K0(Delta x_e) has fallen to 1e-5 of its turning-point value; T = 6-55 ps for
    v/c = 0.6-0.95), tau step 0.6 fs;
  * |E^ind(r_obs, omega)|^2 in the mode-pole approximation at r_obs = (R_obs, 0, 2 um),
    500 energies in hbar omega_WG +- 3 meV;
  * fit A_peak / (1 + ((E - E_WG)/w)^2) with the peak A_peak and E_WG fixed, so that
    only the half width w is fitted (initial guess: half width at half maximum of the data).
Output columns (columns 1-4 as data/Fig2_*.txt):
  v/c | peak |E|^2 ((V s/m)^2) | hbar omega_WG (eV) | w = hbar gamma_f / 2 (eV, half width) | T (ps)

Observation radius: R_obs = 1.001 a, for Fig. 2 and for the image-force curves of Fig. S4.

Prerequisite: python simulations/trajectories_vs_velocity.py [--image-force]
Usage (from the repository root; 5-50 s per velocity and worker, ~21 min per Im(eps) with 4 workers):
    python simulations/field_fits_vs_velocity.py --im-eps 1e-5 [--stride 50] [--workers 4] [--check]
    python simulations/field_fits_vs_velocity.py --im-eps 1e-5 1e-4 1e-3 3e-3 --image-force
"""
import os
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")          # one thread per worker process

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from constants import hb  # noqa: E402
from parallel import default_workers, pmap  # noqa: E402
from ppa_field import (Eind_PPA_spectrum_vectorized_medium2, converged_tau_window,  # noqa: E402
                       lorentzian, ntau_for_window, trajectory_on_tau_grids)
from waveguide import pole_and_residue_from_table  # noqa: E402

A_NM = 200
a = A_NM * 1e-3          # um
RE_EPS = 12.25
Z_OBS = 2.0              # um
LABEL = {1e-5: "1e-05", 1e-4: "1e-04", 1e-3: "1e-03", 3e-3: "3e-03", 5e-3: "5e-03"}
CTX = {}                 # set before the workers are forked


def one_velocity(row):
    beta, E0 = row[0], row[1]
    t, x = np.loadtxt(CTX["traj_dir"] / f"trajectory_beta{beta:.3f}.txt").T
    T_window = converged_tau_window(t, x, a, beta, E0)
    n_tau = ntau_for_window(T_window)
    x_L, x_R = trajectory_on_tau_grids(t, x, a, beta, Z_OBS, T_window, n_tau)
    E_fit = np.linspace(E0 - 0.003, E0 + 0.003, 500)
    _, ER, Ez = Eind_PPA_spectrum_vectorized_medium2(E_fit, beta, CTX["R_obs"], Z_OBS, x_L, x_R, T_window, n_tau,
                                                     CTX["qp"], CTX["Rp"], units="SI")
    y = (np.abs(ER)**2 + np.abs(Ez)**2) / hb          # rescale_fit = 1/hb in the original
    A_fixed = y[np.argmax(y)]
    half = E_fit[y > A_fixed / 2]
    w0 = 0.5 * (half.max() - half.min()) if half.size > 1 else 1e-3
    popt, _ = curve_fit(lambda E, w: lorentzian(E, A_fixed, E0, w), E_fit, y,
                        p0=[w0], bounds=([1e-7], [0.02]), maxfev=50000)
    print(f"Im(eps) = {CTX['im_eps']:g}  v/c = {beta:.3f}  T = +-{T_window * 1e12:.1f} ps  "
          f"gamma_f/omega_WG = {2 * popt[0] / E0:.4e}", flush=True)
    return [beta, A_fixed * hb, E0, popt[0], T_window * 1e12]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--im-eps", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 3e-3, 5e-3])
    ap.add_argument("--image-force", action="store_true", help="use the trajectories with image force")
    ap.add_argument("--r-obs", type=float, default=1.001, help="observation radius R_obs/a (default 1.001)")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th velocity (quick test)")
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help=f"parallel processes (default {default_workers()}: below 60 %% of the cores)")
    ap.add_argument("--traj-dir", type=Path, default=None, help="folder of step 2 (default simulations/output/trajectories[_image_force])")
    ap.add_argument("--out", type=Path, default=ROOT / "simulations" / "output" / "field_fits")
    ap.add_argument("--check", action="store_true", help="compare with data/Fig2_*.txt (data/FigS4_* with --image-force)")
    args = ap.parse_args()

    tag = "_image_force" if args.image_force else ""
    traj_dir = args.traj_dir or ROOT / "simulations" / "output" / f"trajectories{tag}"
    if not traj_dir.exists():
        sys.exit(f"{traj_dir} not found: run simulations/trajectories_vs_velocity.py{' --image-force' if tag else ''} first")
    args.out.mkdir(parents=True, exist_ok=True)

    for im_eps in args.im_eps:
        lab = LABEL.get(im_eps, f"{im_eps:.0e}")
        epsi1 = RE_EPS + 1j * im_eps
        inter = np.loadtxt(ROOT / "data" / "inputs" / f"intersections_ImEps{lab}.txt")[::args.stride]
        disp = np.loadtxt(ROOT / "data" / "inputs" / f"dispersion_TM0_ImEps{lab}.txt")
        qp_of_E, Rp_of_E = pole_and_residue_from_table(disp, epsi1, a)
        CTX.update(traj_dir=traj_dir, R_obs=a * args.r_obs, qp=qp_of_E, Rp=Rp_of_E, im_eps=im_eps)
        rows = pmap(one_velocity, inter, args.workers)

        fn = args.out / f"field_fit{tag}_ImEps{lab}_Robs{args.r_obs:g}a.txt"
        np.savetxt(fn, rows, fmt='%.8e', delimiter='\t',
                   header=f"v/c\tpeak |E|^2 ((V s/m)^2)\thbar omega_WG (eV)\tw = hbar gamma_f/2 (eV)\ttau window T (ps); "
                          f"R_obs = {args.r_obs:g} a{tag}")
        print("wrote", fn)

        if args.check:
            ref_name = (f"FigS4_image_force_ImEps{lab}.txt" if args.image_force else f"Fig2_ImEps{lab}.txt")
            ref = np.loadtxt(ROOT / "data" / ref_name)
            new = np.array(rows)
            idx = [int(np.argmin(np.abs(ref[:, 0] - b))) for b in new[:, 0]]
            rel = np.abs(new[:, 1:4] - ref[idx, 1:4]) / np.abs(ref[idx, 1:4])
            print(f"  vs data/{ref_name}: max relative difference  peak {rel[:, 0].max():.2e}, "
                  f"E_WG {rel[:, 1].max():.2e}, width {rel[:, 2].max():.2e}")


if __name__ == "__main__":
    main()
