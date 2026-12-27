#!/usr/bin/env python3
"""
Step 4 of the velocity scans: photons absorbed by a small particle next to the waveguide,
at z_p beside it, out of the electron's plane (the m = 0 field does not depend on phi; Fig. 3).  Original scripts:
plot_Nabs_with_lorentzian_fit_vs_beta_ba.py (Fig. 3a) and
plot_Nabs_with_lorentzian_fit_vs_beta_detunnings.py (Fig. 3b).

Particle: radius a_p = 20 nm, at z_p = 2 um and a surface-to-surface distance b_p
from the wire (R_obs = a + b_p), Lorentzian polarizability with
omega_p = omega_bar * omega_WG and non-radiative width gamma_p = gamma_f, including radiative
reaction (gamma_rad = (2/3)(omega_p a_p/c)^3 omega_p; --no-radiation omits it).
For every v/c, with the tau window of ppa_field.converged_tau_window (as in step 3):
  1. |E^ind(R_obs, omega)|^2 (Gaussian units) on 500 energies in omega_WG +- 3 meV
     (+- 3.5 meV for the detuning scan), fitted to the area-normalized Lorentzian of
     Eq. (2) with the peak and omega_WG fixed -> A (Lorentzian weight) and gamma_f (FWHM);
  2. N_WG numerical, Eq. (3), over max(10 meV, 10|omega_p-omega_WG|, 100 gamma_p) on an energy grid
     concentrated at omega_WG and omega_p (resonance_grid);
  3. N_WG analytical, Eq. (4);
  4. N_0: direct field of a straight electron at R = a_p (numerical and 2 alpha c a_p omega_p/v^2).
Output columns (columns 1-8 as data/Fig3*.txt):
  v/c | A | hbar omega_WG (eV) | hbar gamma_f (eV) | N_WG num | N_WG ana | N_0 num | N_0 ana | T (ps)
With radiative reaction on (the default), every table Fig3*.txt has a companion
Fig3*_noradiation.txt with the same columns, computed WITHOUT radiative reaction from the same
field spectra, Lorentzian fit and N_WG energy grid (no extra field evaluations; the grid, built for
the wider radiative line, also resolves the narrower one).  N_0 there uses its own grid, as
--no-radiation would.  --no-companion skips these files.

Prerequisite: python simulations/trajectories_vs_velocity.py
Usage (from the repository root):
    python simulations/absorption_vs_velocity.py --panel a --bp 1 10 20 [--stride 50] [--workers 4] [--check]
    python simulations/absorption_vs_velocity.py --panel b --omega-bar 1.000 0.999 0.998 [--check]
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
from absorber import (absorption_loss, analytical_N0, analytical_Nabs_from_overlap,  # noqa: E402
                      hbar_gamma_rad, integrand_Eabs_electron_vectorized)
from constants import eV_to_erg, hb  # noqa: E402
from parallel import default_workers, pmap  # noqa: E402
from ppa_field import (Eind_PPA_spectrum_vectorized_medium2, converged_tau_window,  # noqa: E402
                       lorentzian_E, ntau_for_window, trajectory_on_tau_grids)
from waveguide import pole_and_residue_from_table  # noqa: E402

A_NM = 200
a = A_NM * 1e-3            # um
EPSI1 = 12.25 + 1e-5j
A_SPH_NM = 20.0            # particle radius a_p
Z_UM = 2.0                 # particle position z_p
RESCALE = 1e24             # numerical rescaling of |E|^2 for the fit only
N_GRID = 800               # energies per resonance in the N_WG integral (earlier version: 5000 uniform)
N_GRID_E = 4000            # energies in the N_0 integral (earlier version: 5000 uniform)
CTX = {}                   # set before the workers are forked


def resonance_grid(centers_widths, lo, hi, n):
    """Energies in [lo, hi], n per resonance, E = E_c + w sinh(u) with u uniform (dense within ~w of E_c)."""
    pts = [np.array([lo, hi])]
    for Ec, w in centers_widths:
        u = np.linspace(np.arcsinh((lo - Ec) / w), np.arcsinh((hi - Ec) / w), n)
        pts.append(Ec + w * np.sinh(u))
    return np.unique(np.clip(np.concatenate(pts), lo, hi))


def one_velocity(row):
    bp_nm, omega_bar, fit_halfwindow, radiative = CTX["bp"], CTX["omega_bar"], CTX["win"], CTX["radiative"]
    qp_of_E, Rp_of_E = CTX["qp"], CTX["Rp"]
    a_sph_cm, a_sph_um = A_SPH_NM * 1e-7, A_SPH_NM * 1e-3
    R_obs = a + bp_nm * 1e-3
    beta, hbw_WG = row[0], row[1]
    hbw_p = omega_bar * hbw_WG
    t, x = np.loadtxt(CTX["traj_dir"] / f"trajectory_beta{beta:.3f}.txt").T
    T_window = converged_tau_window(t, x, a, beta, hbw_WG)
    n_tau = ntau_for_window(T_window)
    x_L, x_R = trajectory_on_tau_grids(t, x, a, beta, Z_UM, T_window, n_tau)

    def field_sq(E):
        _, ER, Ez = Eind_PPA_spectrum_vectorized_medium2(E, beta, R_obs, Z_UM, x_L, x_R, T_window, n_tau,
                                                         qp_of_E, Rp_of_E, units="gaussian")
        return np.abs(ER)**2 + np.abs(Ez)**2

    # 1. Lorentzian fit of the field spectrum at the particle position
    E_fit = np.linspace(hbw_WG - fit_halfwindow, hbw_WG + fit_halfwindow, 500)
    y = field_sq(E_fit) * RESCALE
    ymax = y[np.argmax(y)]
    half = E_fit[y > ymax / 2]
    w0 = (half.max() - half.min()) if half.size > 1 else 1e-3
    popt, _ = curve_fit(lambda E, w: lorentzian_E(E, ymax * (w / 2.0), hbw_WG, w), E_fit, y,
                        p0=[w0], bounds=([1e-7], [0.02]), maxfev=50000)
    g_f = popt[0]
    A_f = ymax * (g_f / 2.0) / RESCALE
    hbw_gamma_p = g_f                                  # non-radiative width gamma_p = gamma_f
    g_rad = hbar_gamma_rad(hbw_p, a_sph_cm) if radiative else 0.0

    # 2. numerical N_WG, Eq. (3)
    window = max(0.01, 10 * abs(hbw_p - hbw_WG), 100 * hbw_gamma_p)
    margin = 1e-7
    lo = max(min(hbw_WG, hbw_p) - window, CTX["Emin_disp"] + margin)
    hi = min(max(hbw_WG, hbw_p) + window, CTX["Emax_disp"] - margin)
    E_int = resonance_grid([(hbw_WG, g_f / 2), (hbw_p, (hbw_gamma_p + g_rad) / 2)], lo, hi, N_GRID)
    w_int = E_int / hb
    fsq_int = field_sq(E_int)
    loss = absorption_loss(E_int, a_sph_cm, hbw_p, hbw_gamma_p, radiative)
    E0_ergs = hbw_WG * eV_to_erg
    N_num = np.trapz(fsq_int * loss * w_int, w_int) / (np.pi * E0_ergs)

    # 3. analytical N_WG, Eq. (4)
    N_ana = analytical_Nabs_from_overlap(A_f, hbw_WG, g_f, hbw_p, hbw_gamma_p, a_sph_cm, radiative)

    # 4. direct excitation by the electron, N_0 (R = a_p)
    N0_ana = analytical_N0(a_sph_um, beta, hbw_p, hbw_gamma_p, radiative)
    window_e = max(0.01, 100 * (hbw_gamma_p + g_rad))
    w_e = resonance_grid([(hbw_p, (hbw_gamma_p + g_rad) / 2)], hbw_p - window_e, hbw_p + window_e, N_GRID_E) / hb
    N0_num = np.trapz(integrand_Eabs_electron_vectorized(w_e, beta, a_sph_cm, hbw_p, hbw_gamma_p,
                                                         a_sph_um, Z_UM, radiative), w_e) / E0_ergs
    row = [beta, A_f, hbw_WG, g_f, N_num, N_ana, N0_num, N0_ana, T_window * 1e12]

    # 5. companion without radiative reaction: same field spectrum, fit and N_WG grid
    row0, note0 = None, ""
    if radiative and CTX["companion"]:
        loss0 = absorption_loss(E_int, a_sph_cm, hbw_p, hbw_gamma_p, False)
        N_num0 = np.trapz(fsq_int * loss0 * w_int, w_int) / (np.pi * E0_ergs)
        N_ana0 = analytical_Nabs_from_overlap(A_f, hbw_WG, g_f, hbw_p, hbw_gamma_p, a_sph_cm, False)
        N0_ana0 = analytical_N0(a_sph_um, beta, hbw_p, hbw_gamma_p, False)
        window_e0 = max(0.01, 100 * hbw_gamma_p)
        w_e0 = resonance_grid([(hbw_p, hbw_gamma_p / 2)], hbw_p - window_e0, hbw_p + window_e0, N_GRID_E) / hb
        N0_num0 = np.trapz(integrand_Eabs_electron_vectorized(w_e0, beta, a_sph_cm, hbw_p, hbw_gamma_p,
                                                              a_sph_um, Z_UM, False), w_e0) / E0_ergs
        row0 = [beta, A_f, hbw_WG, g_f, N_num0, N_ana0, N0_num0, N0_ana0, T_window * 1e12]
        note0 = f"; without radiation N_WG = {N_num0:.3f}, N_WG/N_0 = {N_num0 / N0_num0:.1f}"
    print(f"b_p = {bp_nm} nm, omega_p/omega_WG = {omega_bar:.4f}, v/c = {beta:.3f}, T = +-{T_window * 1e12:.1f} ps: "
          f"N_WG = {N_num:.3f}, N_WG/N_0 = {N_num / N0_num:.1f} (num), {N_ana / N0_ana:.1f} (ana){note0}", flush=True)
    return row, row0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", choices=["a", "b"], required=True)
    ap.add_argument("--bp", type=float, nargs="+", default=[1, 10, 20], help="b_p in nm (panel a)")
    ap.add_argument("--omega-bar", type=float, nargs="+", default=[1.000, 0.999, 0.998],
                    help="omega_p/omega_WG (panel b, b_p = 20 nm)")
    ap.add_argument("--no-radiation", action="store_true", help="omit the radiative reaction of the particle")
    ap.add_argument("--no-companion", action="store_true",
                    help="do not write the Fig3*_noradiation.txt companion tables")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th velocity (quick test)")
    ap.add_argument("--workers", type=int, default=default_workers(),
                    help=f"parallel processes (default {default_workers()}: below 60 %% of the cores)")
    ap.add_argument("--traj-dir", type=Path, default=ROOT / "simulations" / "output" / "trajectories")
    ap.add_argument("--out", type=Path, default=ROOT / "simulations" / "output" / "absorption")
    ap.add_argument("--check", action="store_true", help="compare with data/Fig3*.txt")
    args = ap.parse_args()
    if not args.traj_dir.exists():
        sys.exit(f"{args.traj_dir} not found: run simulations/trajectories_vs_velocity.py first")
    args.out.mkdir(parents=True, exist_ok=True)

    inter = np.loadtxt(ROOT / "data" / "inputs" / "intersections_ImEps1e-05.txt")[::args.stride]
    disp = np.loadtxt(ROOT / "data" / "inputs" / "dispersion_TM0_ImEps1e-05.txt")
    qp_of_E, Rp_of_E = pole_and_residue_from_table(disp, EPSI1, a)
    if args.panel == "a":
        cases = [(bp, 1.0, 0.003, f"Fig3a_bp{bp:g}nm.txt") for bp in args.bp]
    else:
        lab = {1.0: "0", 0.999: "1e-3", 0.998: "2e-3"}
        cases = [(20, wb, 0.0035, f"Fig3b_delta{lab.get(round(wb, 3), f'{abs(1 - wb):.0e}')}.txt") for wb in args.omega_bar]

    for bp, wb, win, name in cases:
        CTX.update(bp=bp, omega_bar=wb, win=win, radiative=not args.no_radiation, qp=qp_of_E, Rp=Rp_of_E,
                   traj_dir=args.traj_dir, Emin_disp=np.min(disp[:, 2]), Emax_disp=np.max(disp[:, 2]),
                   companion=not args.no_companion)
        res = pmap(one_velocity, inter, args.workers)
        rows = np.array([r[0] for r in res])
        header = ("v/c | A | hbar omega_WG (eV) | hbar gamma_f (eV) | N_WG num | N_WG ana | N_0 num | N_0 ana | tau window T (ps)\n"
                  f"b_p = {bp:g} nm, omega_p/omega_WG = {wb:.4f}, a_p = {A_SPH_NM:g} nm, z_p = {Z_UM:g} um, "
                  f"gamma_p = gamma_f (non-radiative), radiative reaction {'off' if args.no_radiation else 'on'}")
        np.savetxt(args.out / name, rows, fmt="%.8e", delimiter="\t", header=header)
        print("wrote", args.out / name)
        if res[0][1] is not None:
            name0 = name.replace(".txt", "_noradiation.txt")
            header0 = header.replace("radiative reaction on",
                                     f"radiative reaction OFF (companion of {name}: same field spectra, fit and energy grid)")
            np.savetxt(args.out / name0, np.array([r[1] for r in res]), fmt="%.8e", delimiter="\t", header=header0)
            print("wrote", args.out / name0)
        if args.check:
            ref = np.loadtxt(ROOT / "data" / name)
            idx = [int(np.argmin(np.abs(ref[:, 0] - b))) for b in rows[:, 0]]
            rel = np.abs(rows[:, 1:8] - ref[idx, 1:8]) / np.abs(ref[idx, 1:8])
            print(f"  vs data/{name}: max relative difference per column 2-8: "
                  + " ".join(f"{v:.1e}" for v in rel.max(axis=0)))


if __name__ == "__main__":
    main()
