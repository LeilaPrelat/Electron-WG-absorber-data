"""
Guided TM (m = 0) mode of a dielectric cylinder (radius a, permittivity eps)
in vacuum, and its pole residue (SI Secs. S4A-S4B).

* ``F_TM`` / ``trace_branch``: complex dispersion relation q_WG(omega) of the
  lowest TM band, Eq. (S24b), traced in (Re qa) with a root finder for
  (Im qa, hbar omega).  Used for Fig. 1(b), Fig. S3 and as input for every field
  calculation.
* ``electron_line_intersection``: phase-matching point omega = q v (gray dot in
  Fig. 1(b)), giving hbar omega_WG, q_WG a, Im(q_WG a) and the propagation
  length L_p = a / (2 Im(q_WG a)).
* ``residue_part_PPA_medium2``: residue R_0 of the p-polarized reflection
  coefficient r_q0pp at its pole q = q_WG, Eq. (S26b).

The numerical procedures are those of the original scripts
``TM_dielectric_modes_vs_energy_qR_clipped_normalized.py``,
``TM_energy_mode_vs_beta_normalized.py`` and ``Fresnel_coeff_PPA.py``.
Lengths in um, energies in eV.
"""
import numpy as np
from scipy import special
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, root
from scipy.special import h1vp, hankel1, jv, jvp

from constants import aux, mu1, mu2

EPS2 = 1  # vacuum outside the wire


# ---------------------------------------------------------------------------
# dispersion relation, Eq. (S24b)
# ---------------------------------------------------------------------------
def F_TM(x, kz_re, epsi1, R_microns):
    """
    TM (m = 0) secular equation  eps J0'(Q1 a)/(Q1 a J0) - H0'(Q a)/(Q a H0) = 0,
    split in real and imaginary parts.  x = (Im(q a), hbar omega [eV]),
    kz_re = Re(q a), R_microns = wire radius a (um).
    """
    kz_im, energy = x
    kz_complex_times_R = kz_re + 1j * kz_im
    omegac_times_R = (energy / aux) * R_microns
    kt1 = np.sqrt(epsi1 * mu1 * omegac_times_R**2 - kz_complex_times_R**2)
    kt2 = np.sqrt(EPS2 * mu2 * omegac_times_R**2 - kz_complex_times_R**2)
    if np.imag(kt2) < 0:
        kt2 = -kt2
    J1 = special.jv(0, kt1)
    H2 = special.hankel1(0, kt2)
    J1p = special.jvp(0, kt1)
    H2p = special.h1vp(0, kt2)
    Eq2 = (epsi1 / EPS2) * J1p / (J1 * kt1) - H2p / (H2 * kt2)
    return [np.real(Eq2), np.imag(Eq2)]


def trace_branch(start_energy, start_im, qa_list, epsi1, R_microns, accept_resid=1e-10):
    """
    Trace one TM dispersion branch along the Re(q a) values in qa_list, using
    linear extrapolation of the two previous solutions as the next guess.
    Stops when the root finder fails or the energy jumps by more than 0.3 eV.
    A solution flagged as failed by scipy but with |residual| < accept_resid is
    accepted: hybr reports "not making good progress" when the extrapolated guess
    is already a root to machine precision (this happens at q a = 2.156 for
    Fig. 1(b), depending on floating-point details of the platform).

    Returns an array [Re(qa), Im(qa), hbar omega (eV), |residual|] (4 x N).
    """
    branch_real, branch_imag, branch_energy, branch_resid = [], [], [], []
    current_guess = np.array([start_im, start_energy])
    for i, kz_re in enumerate(qa_list):
        if i > 1:
            dq = qa_list[i - 1] - qa_list[i - 2]
            slope_im = (branch_imag[-1] - branch_imag[-2]) / dq
            slope_E = (branch_energy[-1] - branch_energy[-2]) / dq
            current_guess = np.array([
                branch_imag[-1] + slope_im * (kz_re - qa_list[i - 1]),
                branch_energy[-1] + slope_E * (kz_re - qa_list[i - 1]),
            ])
        sol = root(F_TM, current_guess, args=(kz_re, epsi1, R_microns), method="hybr", tol=1e-12)
        if sol.success or float(np.linalg.norm(sol.fun)) < accept_resid:
            if i > 0 and abs(sol.x[1] - branch_energy[-1]) > 0.3:
                break  # jumped to another branch
            branch_real.append(kz_re)
            branch_imag.append(sol.x[0])
            branch_energy.append(sol.x[1])
            branch_resid.append(float(np.linalg.norm(sol.fun)))
        else:
            break
    return np.array([branch_real, branch_imag, branch_energy, branch_resid])


def trace_branch_robust(start_energy, start_im, qa_list, epsi1, R_microns):
    """
    Variant of trace_branch used for the velocity scans (TM_energy_mode_vs_beta
    _normalized.py): one retry from the last solution when the root finder
    fails, points with an energy jump > 0.5 eV or failed roots are skipped
    instead of ending the branch, and the next guess is the last solution.
    Returns Re(qa), Im(qa), E (eV), |residual| as four arrays.
    """
    branch_real, branch_imag, branch_energy, branch_resid = [], [], [], []
    current_guess = np.array([start_im, start_energy])
    for i, kz_re in enumerate(qa_list):
        if i > 1:
            dq = qa_list[i - 1] - qa_list[i - 2]
            slope_im = (branch_imag[-1] - branch_imag[-2]) / dq
            slope_E = (branch_energy[-1] - branch_energy[-2]) / dq
            current_guess = np.array([
                branch_imag[-1] + slope_im * (kz_re - qa_list[i - 1]),
                branch_energy[-1] + slope_E * (kz_re - qa_list[i - 1]),
            ])
        sol = root(F_TM, current_guess, args=(kz_re, epsi1, R_microns), method="hybr", tol=1e-12)
        if not sol.success and len(branch_energy) > 0:
            retry_guess = np.array([branch_imag[-1], branch_energy[-1]])
            sol = root(F_TM, retry_guess, args=(kz_re, epsi1, R_microns), method="hybr", tol=1e-12)
        if sol.success:
            if i > 0 and abs(sol.x[1] - branch_energy[-1]) > 0.5:
                continue
            branch_real.append(kz_re)
            branch_imag.append(sol.x[0])
            branch_energy.append(sol.x[1])
            branch_resid.append(np.linalg.norm(sol.fun))
            current_guess = sol.x
    return (np.array(branch_real), np.array(branch_imag),
            np.array(branch_energy), np.array(branch_resid))


def electron_line_intersection(qa, im_qa, E, beta, R_microns):
    """
    Crossings of the TM branch E(qa) with the electron line E = hbar*v*q.
    Returns a list of (q_WG a, hbar omega_WG [eV], Im(q_WG a), L_p [um]).
    """
    qa = np.asarray(qa, dtype=float)
    E = np.asarray(E, dtype=float)
    im_qa = np.asarray(im_qa, dtype=float)
    m = np.isfinite(qa) & np.isfinite(E) & np.isfinite(im_qa)
    qa, E, im_qa = qa[m], E[m], im_qa[m]
    idx = np.argsort(qa)
    qa, E, im_qa = qa[idx], E[idx], im_qa[idx]

    E_TM = PchipInterpolator(qa, E, extrapolate=False)
    q_im_TM = PchipInterpolator(qa, im_qa, extrapolate=False)

    def h(qa_val):
        return E_TM(qa_val) - aux * beta * qa_val / R_microns

    hvals = h(qa)
    brackets = np.where(np.sign(hvals[:-1]) * np.sign(hvals[1:]) < 0)[0]
    roots = []
    for i in brackets:
        q_star = brentq(h, qa[i], qa[i + 1])
        E_star = float(E_TM(q_star))
        im_qstar = float(q_im_TM(q_star))
        roots.append((q_star, E_star, im_qstar, R_microns / (2 * im_qstar)))
    return roots


# ---------------------------------------------------------------------------
# residue of r_q0pp at q = q_WG, Eq. (S26b)  (verbatim from Fresnel_coeff_PPA.py)
# ---------------------------------------------------------------------------
def residue_part_PPA_medium2(epsi1, omegac, qp, a):
    """
    Pole-polariton approximation for m=0 TM:
    return the residue part A(omega)
    of  r(q) ~ A(omega) / (q - q_p)
    with A(omega) = -N(q_p)/dD_dq(q_p).

    epsi1: permittivity of the wire; omegac = omega/c (1/um); qp: complex pole
    (1/um); a: radius (um).  dD/dq by a central finite difference.
    """

    def Qfunction(omegac, q, a, epsi1):
        omegac_times_a = omegac * a
        scale = np.abs(omegac_times_a**2) + np.abs((q * a)**2) + 1.0
        delta = 1e-14 * scale

        Qa = np.sqrt(omegac_times_a**2 - (q * a)**2 + 1j * delta)
        Q1a = np.sqrt(epsi1 * omegac_times_a**2 - (q * a)**2 + 1j * delta)

        Qa = np.where(np.imag(Qa) < 0, -Qa, Qa)
        Q1a = np.where(np.imag(Q1a) < 0, -Q1a, Q1a)
        return Qa, Q1a

    def bessel_ratios(omegac, q, a, epsi1):
        Qa, Q1a = Qfunction(omegac, q, a, epsi1)
        J0_Q = jv(0, Qa)
        J0_Q1 = jv(0, Q1a)
        J0p_Q = jvp(0, Qa, n=1)
        J0p_Q1 = jvp(0, Q1a, n=1)
        H0_Q = hankel1(0, Qa)
        H0p_Q = h1vp(0, Qa, n=1)
        f1 = J0p_Q1 / J0_Q1          # J0'(Q1a)/J0(Q1a)
        f = J0p_Q / J0_Q             # J0'(Qa)/J0(Qa)
        g = H0p_Q / H0_Q             # H0'(Qa)/H0(Qa)
        ratio = J0_Q / H0_Q          # J0(Qa)/H0(Qa)
        return f1, f, g, ratio, Qa, Q1a

    def D_tm_m0(omegac, q, a, epsi1):
        f1, f, g, ratio, Qa, Q1a = bessel_ratios(omegac, q, a, epsi1)
        Q = Qa / a
        Q1 = Q1a / a
        return Q1 * g - epsi1 * Q * f1

    def N_m0(omegac, q, a, epsi1):
        f1, f, g, ratio, Qa, Q1a = bessel_ratios(omegac, q, a, epsi1)
        Q = Qa / a
        Q1 = Q1a / a
        num_small = Q1 * f - epsi1 * Q * f1
        return num_small * ratio

    def dD_dq(omegac, q, a, epsi1, h):
        return (D_tm_m0(omegac, q + h, a, epsi1) - D_tm_m0(omegac, q - h, a, epsi1)) / (2 * h)

    h = 1e-6 * np.maximum(1.0, np.abs(qp))
    return -N_m0(omegac, qp, a, epsi1) / dD_dq(omegac, qp, a, epsi1, h)


def pole_and_residue_from_table(disp_table, epsi1, a):
    """
    Interpolated q_WG(E) and R_0(E) from a dispersion table (rows = points,
    columns Re(qa), Im(qa), E (eV), as returned by np.loadtxt on the files
    data/inputs/dispersion_TM0_*.txt).  Linear interpolation in E, as in the
    original scripts.  Returns qp_of_E (1/um) and Rp_of_E used by ppa_field.
    """
    from scipy.interpolate import interp1d
    disp_data = np.asarray(disp_table).T
    qa_re_interp = interp1d(disp_data[2], disp_data[0], kind="linear")
    qa_im_interp = interp1d(disp_data[2], disp_data[1], kind="linear")

    def qp_of_E(E_eV):
        return (qa_re_interp(E_eV) + 1j * qa_im_interp(E_eV)) / a

    def Rp_of_E(E_eV):
        return residue_part_PPA_medium2(epsi1, E_eV / aux, qp_of_E(E_eV), a)

    return qp_of_E, Rp_of_E
