#!/usr/bin/env python3
"""
Step 1 of the velocity scans: dispersion of the lowest TM (m = 0) guided mode
and its phase-matching point omega = q v for v/c = 0.600 ... 0.950 (Fig. S3,
and the input of Figs. 2, 3, S4).  Original script: TM_energy_mode_vs_beta_normalized.py.

For each Im(eps) the branch is traced on 8000 values of Re(q a) in [0.8, 3.2]
(start at hbar omega = 1.5 eV, Im(q a) = 0.01), then intersected with the
electron line for every velocity.
Outputs (in --out, default simulations/output/dispersion/):
  dispersion_TM0_ImEps{..}.txt     Re(qa), Im(qa), hbar omega (eV), |residual|
  intersections_ImEps{..}.txt      v/c, hbar omega_WG (eV), Re(q_WG a), Im(q_WG a), L_p (um)
These are the files of data/inputs/.

Usage (from the repository root, ~3 s per Im(eps)):
    python simulations/dispersion_vs_velocity.py [--im-eps 1e-5 1e-4 ...] [--check]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from constants import aux  # noqa: E402
from waveguide import trace_branch_robust  # noqa: E402

R_NANO = 200
RE_EPS = 12.25
BETAS = np.arange(0.6, 0.951, 0.001)
LABEL = {1e-5: "1e-05", 1e-4: "1e-04", 1e-3: "1e-03", 3e-3: "3e-03", 5e-3: "5e-03"}


def run(im_eps, out):
    R_microns = R_NANO * 1e-3
    epsi1 = RE_EPS + 1j * im_eps
    qa_scan = np.linspace(3.2, 0.8, 8000)
    qa_vals, im_qa_vals, E_vals, resid_vals = trace_branch_robust(1.5, 0.01, qa_scan, epsi1, R_microns)
    lab = LABEL.get(im_eps, f"{im_eps:.0e}")
    np.savetxt(out / f"dispersion_TM0_ImEps{lab}.txt", np.transpose([qa_vals, im_qa_vals, E_vals, resid_vals]),
               fmt='%1.11e', delimiter='\t',
               header=f'Re(kz*R) \t Im(kz*R) \t energy (eV) \t |Eq| \t TM branch R={R_NANO}nm')

    idx = np.argsort(qa_vals)
    qa_s, im_qa_s, E_s = qa_vals[idx], im_qa_vals[idx], E_vals[idx]
    f_E = PchipInterpolator(qa_s, E_s, extrapolate=False)
    f_im = PchipInterpolator(qa_s, im_qa_s, extrapolate=False)
    rows = []
    for beta in BETAS:
        def h(q):
            return f_E(q) - aux * beta * q / R_microns
        hv = h(qa_s)
        m = np.isfinite(hv)
        cq, ch = qa_s[m], hv[m]
        for i in np.where(np.sign(ch[:-1]) * np.sign(ch[1:]) < 0)[0]:
            try:
                q_star = brentq(h, cq[i], cq[i + 1])
            except ValueError:
                continue
            im_q = float(f_im(q_star))
            rows.append([beta, float(f_E(q_star)), q_star, im_q, R_microns / (2 * im_q)])
    header = ("TM Mode Intersections\n"
              f"Parameters: Re(epsi1)={RE_EPS}, Im(epsi1)={im_eps}, R={R_NANO}nm\n"
              f"{'v/c':<14} {'hb*omega (eV)':<18} {'Re(q*a)':<15} {'Im(q*a)':<15} {'Lp (um)':<15}")
    fn = out / f"intersections_ImEps{lab}.txt"
    np.savetxt(fn, rows, fmt='%1.8e', delimiter='\t', header=header)
    print("wrote", fn)
    return lab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--im-eps", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 3e-3, 5e-3])
    ap.add_argument("--out", type=Path, default=ROOT / "simulations" / "output" / "dispersion")
    ap.add_argument("--check", action="store_true", help="compare with data/inputs/")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for im in args.im_eps:
        lab = run(im, args.out)
        if args.check:
            for name in (f"dispersion_TM0_ImEps{lab}.txt", f"intersections_ImEps{lab}.txt"):
                ref = np.loadtxt(ROOT / "data" / "inputs" / name)
                new = np.loadtxt(args.out / name)
                d = np.max(np.abs(ref - new)) if ref.shape == new.shape else np.inf
                print(f"  {name}: max |difference| = {d:.3e}")


if __name__ == "__main__":
    main()
