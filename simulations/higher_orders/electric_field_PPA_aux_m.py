#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2026

@author: lprelat

Induced electric field of the azimuthal orders m >= 1 in the vacuum around the
dielectric cylinder (R > a, "medium2"), Eqs. (S16a,b), with components (R, phi, z):

  g^ind_{0,qmp} = i pi Q0 e^{im(phi-phi0)} H_m(Q0 R0) r_qmpp [ iq H_m'(Q0 R), -mq/(Q0 R) H_m(Q0 R), Q0 H_m(Q0 R) ]
  g^ind_{0,qms} = (i pi Q0 w/c) e^{im(phi-phi0)} H_m(Q0 R0) r_qmsp [ im/(Q0 R) H_m(Q0 R), -H_m'(Q0 R), 0 ]

with H_m = H_m^(1).  NOTE: in the draft the first entry of S16b reads
im/(Q0 R) H_m'(Q0 R); it has to be H_m(Q0 R) (no prime): with the prime div E != 0,
and only H_m gives the H_z = Q0 H_m(Q0 R) used in the first row of Eq. (S21b).

Same conventions as electric_field_PPA_aux.py: R = radial coordinate of the
observation point, a = radius of the cylinder, x_e = radial position of the electron
x_e(tau), phi_e its azimuth, s = z - v tau, qR = q*R the integration variable, and

  f_{w tau}(r) = int dq/(2 pi) e^{iq(z - v tau)} [g_{0,qmp} + g_{0,qms}](R, x_e, q, w) / (i pi w/c)

which for m = 0 is exactly f_eq19a_integrand_medium2 (and the pole terms below reduce
to f_eq19b_pole_plus/minus_medium2_vec).

The Fresnel coefficients have no closed form for m >= 1, so they are read from files:
  - fresnel_coeff_m<m>_electron_line<label>.txt  (hybrid_modes_m_ge1_energy_qR_det_fresnel.py)
        r_qmsp, r_qmpp ONLY on the electron line q = w/v: enough for a straight trajectory
        at fixed x_e with an infinite window (the tau-integral forces q = w/v).
  - PPA_poles_residues_m<m><label>.txt  (PPA_poles_residues_hybrid_m.py)
        complex pole qp(E) and residues Rpp(E), Rsp(E) of each branch: the PPA,
        valid for any x_e(tau) and any window (m >= 1 version of qp_of_E, Rp_of_E).
Both are interpolated over energy (see fresnel_coeff_of_E and load_PPA_file).

Exact symmetries of Eqs. (S21b,c) used here (checked numerically):
    r_qmpp(-q) = r_qmpp(q),   r_qmsp(-q) = -r_qmsp(q)          (poles at +-qp)
    r_{q,-m,pp} = r_{qmpp},   r_{q,-m,sp} = -r_{qmsp}          (order -m)
"""
import numpy as np
from scipy.special import hankel1, h1vp, jv, jvp
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline

import os
pwd = os.path.dirname(os.path.abspath(__file__))

try:
    from global_constants import constants
    hb, c, alpha, me_c2_eV, mu1, mu2 = constants()
except ImportError:                       # standalone use, same values
    hb, c = 6.582119569e-16, 2.99792458e14
aux = hb*c

#%%

# parameters of the data files (must match the scripts that created them)
a_cyl = 0.2                               # radius of the cylinder in microns (R_nano = 200)
epsi1_files = 12.25 + 1j*1e-5            # dielectric constant inside the cylinder
label_files = '_Re_epsi1_12.25_Im_epsi1_1.0e-05_R200nm_beta0.70'


# ----------------------------
# Helpers (same as electric_field_PPA_aux.py)
# ----------------------------
def sqrt_phys(z):
    """
    Branch choice: flip sign so Im(sqrt) >= 0 (outgoing/evanescent convention).
    """
    w = np.sqrt(z)
    w = np.asarray(w)
    w = np.where(np.imag(w) < 0, -w, w)
    return w

def QR_of_q(qR, omegacR):
    """
    QR = sqrt((k*R)^2 - (q*R)^2 + i0+). delta gives a tiny +i shift for stability.
    """
    scale = abs(omegacR**2) + abs((qR)**2) + 1.0
    delta = 1e-14 * scale
    return sqrt_phys(omegacR**2 - qR**2 + 1j*delta)


# ----------------------------
# Data files -> functions of the energy
# ----------------------------
def load_fresnel_file(m, label=label_files, path=pwd):
    """
    Reads fresnel_coeff_m<m>_electron_line<label>.txt
    Returns
    -------
    E : energy in eV
    qa : q*a on the electron line q = omega/v (a = radius of the cylinder)
    r_sp, r_pp : complex Fresnel coefficients r_qmsp, r_qmpp
    E_poles_header : pole energies listed in the header
    """
    fname = os.path.join(path, 'fresnel_coeff_m%i_electron_line' % m + label + '.txt')
    d = np.loadtxt(fname)
    E_poles_header = []
    with open(fname) as f:
        for line in f:
            if not line.startswith('#'):
                break
            if 'poles' in line and '=' in line:
                E_poles_header = [float(x) for x in line.split('=')[-1].split(',') if x.strip()]
    return d[:, 0], d[:, 1], d[:, 4] + 1j*d[:, 5], d[:, 8] + 1j*d[:, 9], E_poles_header


def fit_pole_joint(E, r_list, i, npts=16, deg=3):
    """
    Local rational fit around the grid point i, with a pole shared by all r in r_list:
        r_k(E) ~ P_k(x)/(x - x_p),   x = E - E[i],   P_k polynomial of degree deg
    (linear least squares on r_k x = x_p r_k + P_k(x)).
    Returns the complex pole E_p (eV) and the residues C_k = P_k(x_p) (eV):
        r_k(E) ~ C_k/(E - E_p) near the pole.
    """
    j = np.sort(np.argsort(np.abs(E - E[i]))[:npts])
    x = E[j] - E[i]
    s = np.max(np.abs(x))
    xs = x/s
    K, nP = len(r_list), deg + 1
    A = np.zeros((K*len(j), 1 + K*nP), dtype=complex)
    b = np.zeros(K*len(j), dtype=complex)
    for k, r in enumerate(r_list):
        w = 1/np.abs(r[j])                      # every equation O(1)
        rows = slice(k*len(j), (k + 1)*len(j))
        A[rows, 0] = r[j]*w
        for p in range(nP):
            A[rows, 1 + k*nP + p] = xs**p*w
        b[rows] = r[j]*xs*w
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    xp = sol[0]
    C = [np.polyval(sol[1 + k*nP:1 + (k + 1)*nP][::-1], xp)*s for k in range(K)]
    return E[i] + xp*s, C


def find_poles_electron_line(E, r_pp, r_sp, E_hint=(), window=40, prominence=10.0):
    """
    Poles of r_qmpp, r_qmsp along the electron line (crossings with the branches).
    Candidates: header energies + local maxima of |r_pp|+|r_sp| that stand out from
    their neighbourhood; each one is fitted with fit_pole_joint and kept only if the
    fit is a genuine (narrow) pole close to the candidate.
    Returns a list of (E_p, [C_pp, C_sp]).
    """
    A = np.abs(r_pp) + np.abs(r_sp)
    N = len(E)
    cand = set(int(np.argmin(np.abs(E - Eh))) for Eh in E_hint)
    for i in np.where((A[1:-1] > A[:-2]) & (A[1:-1] > A[2:]))[0] + 1:
        lo, hi = max(0, i - window), min(N, i + window + 1)
        if A[i] > prominence*np.median(A[lo:hi]):
            cand.add(int(i))
    poles = []
    for i in sorted(cand):
        i = int(np.argmax(A[max(0, i - 3):min(N, i + 4)])) + max(0, i - 3)   # local peak
        Ep, C = fit_pole_joint(E, [r_pp, r_sp], i)
        dE = E[min(i + 1, N - 1)] - E[max(i - 1, 0)]
        is_pole = (abs(Ep.real - E[i]) < dE) and (abs(Ep.imag) < dE) and \
                  (abs(C[0]/(E[i] - Ep)) + abs(C[1]/(E[i] - Ep)) > 0.3*A[i])
        if is_pole and all(abs(Ep - P[0]) > 1e-9 for P in poles):
            poles.append((Ep, C))
    return poles


def fresnel_coeff_of_E(m, label=label_files, path=pwd, pole_subtract=True):
    """
    Interpolation over energy of the Fresnel coefficients of the file (electron line).

    The poles (crossings with the branches) have widths ~1e-6 eV (Im epsi1 = 1e-5),
    much narrower than the energy step of the file, so a plain spline cannot follow
    them.  With pole_subtract=True every pole is fitted (fit_pole_joint), the pole
    terms C/(E - E_p) are removed, the smooth remainder is splined (Re and Im) and the
    pole terms are added back analytically.

    Returns
    -------
    rpp_of_E, rsp_of_E : callables E(eV) -> complex r_qmpp, r_qmsp on q = omega/v
                         (NaN outside the energy range of the file)
    poles : list of (E_p, [C_pp, C_sp])
    """
    E, qa, r_sp, r_pp, E_hint = load_fresnel_file(m, label, path)
    poles = find_poles_electron_line(E, r_pp, r_sp, E_hint) if pole_subtract else []

    def make(r, k):
        bg = r - sum(C[k]/(E - Ep) for Ep, C in poles)
        cs_re, cs_im = CubicSpline(E, bg.real), CubicSpline(E, bg.imag)

        def r_of_E(E_eV):
            E_eV = np.asarray(E_eV, dtype=float)
            out = cs_re(E_eV) + 1j*cs_im(E_eV)
            for Ep, C in poles:
                out = out + C[k]/(E_eV - Ep)
            return np.where((E_eV >= E[0]) & (E_eV <= E[-1]), out, np.nan)
        return r_of_E

    return make(r_pp, 0), make(r_sp, 1), poles


def load_PPA_file(m, label=label_files, path=pwd, a=a_cyl):
    """
    Reads PPA_poles_residues_m<m><label>.txt (PPA_poles_residues_hybrid_m.py).
    Returns a list with one dict per branch:
        'branch', 'E_min', 'E_max',
        'qp_of_E'  : E(eV) -> complex pole qp in 1/microns (Im qp > 0)
        'Rpp_of_E' : E(eV) -> residue of r_qmpp at +qp in 1/microns, r_qmpp ~ Rpp/(q - qp)
        'Rsp_of_E' : E(eV) -> residue of r_qmsp at +qp in 1/microns, r_qmsp ~ Rsp/(q - qp)
    (cubic splines of Re and Im; NaN outside [E_min, E_max]).  At -qp the residues are
    -Rpp and +Rsp; for the order -m use Rpp and -Rsp (same qp).
    """
    d = np.loadtxt(os.path.join(path, 'PPA_poles_residues_m%i' % m + label + '.txt'))
    branches = []
    for ib in np.unique(d[:, 0]).astype(int):
        b = d[d[:, 0] == ib]
        if len(b) < 4:
            continue
        branches.append(_branch_dict(ib, b[:, 1], (b[:, 2] + 1j*b[:, 3])/a,
                                     (b[:, 4] + 1j*b[:, 5])/a, (b[:, 6] + 1j*b[:, 7])/a))
    return branches


# ----------------------------
# Eqs. (S16a), (S16b): induced field of order m in the vacuum (R > a)
# ----------------------------
def g_ind_S16a_medium2(omegac, R, x_e, dphi, m, rpp, qR):
    """
    Parameters
    ----------
    omegac : omega/c in 1/microns
    R : radial coordinate in microns (R > a)
    x_e : radial position of the electron R0 in microns (x_e > a)
    dphi : phi - phi_e
    m : azimuthal order (any integer)
    rpp : Fresnel coefficient r_qmpp at (q, omega) (or its residue, for the pole terms)
    qR : variable q*R
    Returns
    -------
    (gR, gPhi, gZ) of Eq. (S16a) in 1/microns^2
    """
    omegacR = omegac*R
    QR = QR_of_q(qR, omegacR)
    Hm_R = hankel1(m, QR)
    Hmp_R = h1vp(m, QR, n=1)                # derivative w.r.t. argument
    Hm_xe = hankel1(m, QR*x_e/R)

    pref = 1j*np.pi*QR*np.exp(1j*m*dphi)*Hm_xe*rpp
    gR = pref*(1j*qR)*Hmp_R
    gPhi = pref*(-m*qR/QR)*Hm_R
    gZ = pref*QR*Hm_R
    return gR/R**2, gPhi/R**2, gZ/R**2


def g_ind_S16b_medium2(omegac, R, x_e, dphi, m, rsp, qR):
    """
    Same as g_ind_S16a_medium2 for Eq. (S16b) (s-polarized induced field, r_qmsp),
    with the first entry im/(Q0R) H_m(Q0R) (see the note at the top).
    Returns (gR, gPhi, gZ) in 1/microns^2
    """
    omegacR = omegac*R
    QR = QR_of_q(qR, omegacR)
    Hm_R = hankel1(m, QR)
    Hmp_R = h1vp(m, QR, n=1)
    Hm_xe = hankel1(m, QR*x_e/R)

    pref = 1j*np.pi*QR*omegacR*np.exp(1j*m*dphi)*Hm_xe*rsp
    gR = pref*(1j*m/QR)*Hm_R
    gPhi = -pref*Hmp_R
    gZ = 0*pref
    return gR/R**2, gPhi/R**2, gZ/R**2


# ----------------------------
# Eq. (19a) for order m: integrand over qR
# f_{w tau}(r) = int dq/(2 pi) e^{iq(z - v tau)} [g_{0,qmp} + g_{0,qms}] / (i pi w/c)
# ----------------------------
def f_eq19a_integrand_medium2_m(omegac, beta, R, phi, z, tau, x_e, phi_e, m, rpp, rsp, qR):
    """
    Parameters
    ----------
    omegac : omega/c in 1/microns
    beta : v/c
    R, phi, z : observation point (R in microns, R > a)
    tau : (z-zprime)/v in seconds
    x_e : trajectory of the electron xe(tau) in microns, phi_e its azimuth
    m : azimuthal order
    rpp, rsp : Fresnel coefficients r_qmpp, r_qmsp at (qR/R, omega)
    qR : variable q*R
    Returns
    -------
    (fR, fPhi, fZ) integrand over qR (same normalization as f_eq19a_integrand_medium2,
    to which it reduces for m = 0, rsp = 0). Broadcasts over qR, tau, x_e.
    NOTE: it needs r(q, omega) at every qR of the integration grid; the electron-line file
    only gives q = omega/v -> use the PPA pole terms (below) or an exact solve of Eq. (S21).
    """
    s_norm_R = z/R - tau*beta*c/R           # appears in exp(i q s)
    phase = np.exp(1j*qR*s_norm_R)
    dphi = phi - phi_e

    gpR, gpPhi, gpZ = g_ind_S16a_medium2(omegac, R, x_e, dphi, m, rpp, qR)
    gsR, gsPhi, gsZ = g_ind_S16b_medium2(omegac, R, x_e, dphi, m, rsp, qR)

    ## 1/(i pi omega/c) and 1/R from the change of variables (integrating in terms of qR)
    norm = phase/(1j*np.pi*omegac*R)
    return norm*(gpR + gsR), norm*(gpPhi + gsPhi), norm*(gpZ + gsZ)


# ----------------------------
# Eq. (19b) for order m: pole terms (PPA), vectorized in tau
#   tau < z/v (s > 0): close in Im q > 0 -> +i Res at q = +qp  (residues Rpp, Rsp)
#   tau > z/v (s < 0): close in Im q < 0 -> -i Res at q = -qp  (residues -Rpp, +Rsp)
# Hankel functions are kept (no K_m), as in f_eq19b_analytic_medium1.
# ----------------------------
def f_eq19b_pole_plus_medium2_m_vec(omegac, beta, R, phi, z, tau_arr, x_e_arr, phi_e, m, qp, Rpp, Rsp):
    """
    Vectorized (+qp) pole contribution of order m, medium 2. Intended for tau < z/v (s>0).
    qp : complex pole in 1/microns (Im qp > 0); Rpp, Rsp : residues in 1/microns
    (for the order -m call it with -m, Rpp, -Rsp).
    Returns (fR, fPhi, fZ)(tau) with the same units as f_eq19b_pole_plus_medium2_vec
    """
    tau_arr = np.asarray(tau_arr)
    x_e_arr = np.asarray(x_e_arr)
    qpR = qp*R
    ## residues in the variable qR: Res_qR r = R*Res_q r; i*Res of the qR-integrand
    fR, fPhi, fZ = f_eq19a_integrand_medium2_m(omegac, beta, R, phi, z, tau_arr, x_e_arr, phi_e,
                                               m, Rpp*R, Rsp*R, qpR)
    return 1j*fR, 1j*fPhi, 1j*fZ


def f_eq19b_pole_minus_medium2_m_vec(omegac, beta, R, phi, z, tau_arr, x_e_arr, phi_e, m, qp, Rpp, Rsp):
    """
    Vectorized (-qp) pole contribution of order m, medium 2. Intended for tau > z/v (s<0).
    Residues at -qp: -Rpp (r_qmpp even in q) and +Rsp (r_qmsp odd in q).
    For m = 0 this is f_eq19b_pole_minus_medium2_vec (R-component flips, z-component not).
    """
    tau_arr = np.asarray(tau_arr)
    x_e_arr = np.asarray(x_e_arr)
    qpR = qp*R
    fR, fPhi, fZ = f_eq19a_integrand_medium2_m(omegac, beta, R, phi, z, tau_arr, x_e_arr, phi_e,
                                               m, -Rpp*R, Rsp*R, -qpR)
    return -1j*fR, -1j*fPhi, -1j*fZ


# ----------------------------
# Straight trajectory x_e = const, infinite window: the tau-integral of Eq. (19) gives
#   int dtau e^{i w tau} int dq/(2pi) e^{iq(z - v tau)} F(q) = (1/v) F(w/v) e^{i w z/v}
# so only the electron line q = w/v is needed (Fresnel file)
# ----------------------------
def f_electron_line_medium2_m(omegac, beta, R, phi, z, x_e, phi_e, m, rpp, rsp):
    """
    Parameters
    ----------
    omegac : omega/c in 1/microns
    beta : v/c
    R, phi, z : observation point
    x_e, phi_e : constant radial position and azimuth of the electron
    m : azimuthal order
    rpp, rsp : r_qmpp, r_qmsp on the electron line at this energy (fresnel_coeff_of_E)
    Returns
    -------
    (fR, fPhi, fZ) = int dtau e^{i omega tau} f_{omega tau}(r)  (same units as the
    tau-integrals of Eind_PPA_spectrum_vectorized_medium2, before pi*beta*conv)
    """
    qeR = omegac*R/beta                      # q = omega/v
    fR, fPhi, fZ = f_eq19a_integrand_medium2_m(omegac, beta, R, phi, z, 0.0, x_e, phi_e,
                                               m, rpp, rsp, qeR)
    fac = R/(beta*c)                         # (1/v) and dq = dqR/R
    return fR*fac, fPhi*fac, fZ*fac


def f_PPA_electron_line_medium2_m(omegac, beta, R, phi, z, x_e, phi_e, m, qp, Rpp, Rsp):
    """
    Same as f_electron_line_medium2_m but with the PPA: tau-integral of the two pole
    terms for x_e = const and an infinite window (needs Im qp > 0):
        e^{i w z/v} [ rho_+/(w - qp v) + rho_-/(w + qp v) ],
    rho_+- the qR-residues of the integrand at +-qp.  Useful to compare the PPA with the
    exact electron-line result (they coincide close to each crossing).
    """
    v = beta*c
    tau0 = z/v                               # s = 0 -> exp(+-i qp s) = 1
    fp = f_eq19b_pole_plus_medium2_m_vec(omegac, beta, R, phi, z, tau0, x_e, phi_e, m, qp, Rpp, Rsp)
    fm = f_eq19b_pole_minus_medium2_m_vec(omegac, beta, R, phi, z, tau0, x_e, phi_e, m, qp, Rpp, Rsp)
    w = omegac*c
    e = np.exp(1j*w*z/v)
    ## fp = i*rho_+, fm = -i*rho_-
    return tuple(e*(p/1j/(w - qp*v) + mm/(-1j)/(w + qp*v)) for p, mm in zip(fp, fm))


# ----------------------------
# Exact Fresnel coefficients (Eq. S21), needed by the full numerics
# ----------------------------
def _S21_system(m, qa, ka, epsi1):
    """Matrix of Eq. (S21b) with its columns divided by J_m(Q1 a), H_m(Q0 a) (O(1) entries
    even for large q), source of Eq. (S21c), and the column factors J_m(Q1 a), H_m(Q0 a)."""
    qa, ka = np.broadcast_arrays(np.asarray(qa, dtype=complex), np.asarray(ka, dtype=float))
    delta = 1e-15
    k1a = np.sqrt(epsi1)*ka
    u1 = np.sqrt(epsi1*ka**2 - qa**2 + 1j*delta)
    u0 = np.sqrt(ka**2 - qa**2 + 1j*delta)
    u0 = np.where(np.imag(u0) < 0, -u0, u0)
    u1 = np.where(np.imag(u1) < 0, -u1, u1)
    se = np.sqrt(epsi1)
    J1, J1p = jv(m, u1), jvp(m, u1)
    H0, H0p = hankel1(m, u0), h1vp(m, u0)
    J0, J0p = jv(m, u0), jvp(m, u0)
    z = np.zeros(qa.shape, dtype=complex)
    JpJ, HpH = J1p/J1, H0p/H0
    row1 = [se*u1/k1a + z, -u0/ka + z, z, z]
    row2 = [JpJ + z, -HpH + z, m*qa/(k1a*u1) + z, -m*qa/(ka*u0) + z]
    row3 = [z, z, u1/k1a + z, -u0/ka + z]
    row4 = [se*m*qa/(k1a*u1) + z, -m*qa/(ka*u0) + z, se*JpJ + z, -HpH + z]
    Mn = np.moveaxis(np.array([row1, row2, row3, row4]), [0, 1], [-2, -1])
    S = np.moveaxis(np.array([z, m*qa/(ka*u0)*J0 + z, u0/ka*J0 + z, J0p + z]), 0, -1)
    return Mn, S, J1, H0


def fresnel_coeff_S21(m, q, omegac, epsi1=epsi1_files, a=a_cyl):
    """
    Exact [r_qmpp, r_qmsp] of Eq. (S21a) (4x4 system of Eqs. S21b,c) at any complex q:
    the m >= 0 replacement of rpp_fresnel_coeff (for m = 0, r_qmsp = 0 and r_qmpp is the
    TM coefficient).  Same matrix as hybrid_modes_m_ge1_energy_qR_det_fresnel.py.
    Parameters
    ----------
    m : azimuthal order
    q : wavevector along the axis in 1/microns (array, complex allowed)
    omegac : omega/c in 1/microns (broadcastable with q)
    epsi1, a : dielectric constant and radius (microns) of the cylinder
    Returns
    -------
    r_qmpp, r_qmsp
    """
    Mn, S, J1, H0 = _S21_system(m, np.asarray(q, dtype=complex)*a, np.asarray(omegac, dtype=float)*a, epsi1)
    X = np.linalg.solve(Mn, S[..., None])[..., 0]
    return X[..., 3]/H0, X[..., 1]/H0


def pole_and_residues_S21(m, qp0, omegac, epsi1=epsi1_files, a=a_cyl, tol=1e-14):
    """
    Exact complex pole of order m near qp0 (1/microns) at omegac: Newton on det M_qm
    (TM block for m = 0), and the residues of r_qmpp, r_qmsp (contour integral).
    Returns qp, Rpp, Rsp in 1/microns (r ~ R/(q - qp)).
    """
    ka = float(omegac*a)

    def det(qa):
        Mn, _, J1, H0 = _S21_system(m, qa, ka, epsi1)
        if m == 0:
            return np.linalg.det(Mn[..., 2:, 2:])*J1*H0
        return np.linalg.det(Mn)*(J1*H0)**2

    qa = complex(qp0*a)
    for _ in range(40):
        h = 1e-7*max(1.0, abs(qa))
        dq = det(qa)/((det(qa + h) - det(qa - h))/(2*h))
        qa -= dq
        if abs(dq) < tol:
            break
    rho = min(1e-3, 0.25*(qa.real - ka))
    w = rho*np.exp(2j*np.pi*np.arange(64)/64)
    rpp, rsp = fresnel_coeff_S21(m, (qa + w)/a, omegac, epsi1, a)
    return qa/a, np.mean(rpp*w)/a, np.mean(rsp*w)/a


def _branch_dict(ib, E_b, qp, Rpp, Rsp):
    """Branch with cubic splines of Re and Im of qp, Rpp, Rsp (1/microns), NaN outside."""
    def spline(y):
        cs_re, cs_im = CubicSpline(E_b, np.real(y)), CubicSpline(E_b, np.imag(y))

        def f(E_eV):
            E_eV = np.asarray(E_eV, dtype=float)
            out = cs_re(E_eV) + 1j*cs_im(E_eV)
            return np.where((E_eV >= E_b[0]) & (E_eV <= E_b[-1]), out, np.nan)
        return f
    return {'branch': ib, 'E_min': E_b[0], 'E_max': E_b[-1],
            'qp_of_E': spline(qp), 'Rpp_of_E': spline(Rpp), 'Rsp_of_E': spline(Rsp)}


def load_PPA_window(m, E_lo, E_hi, dE=1e-4, label=label_files, path=pwd, a=a_cyl, epsi1=epsi1_files):
    """
    Same as load_PPA_file but with the poles and residues recomputed EXACTLY (Newton +
    contour, pole_and_residues_S21, seeded by the table) on a fine grid of step dE (eV) in
    [E_lo, E_hi].  Use it near a crossing: there the resonance is ~1e5-1e6 times the
    background, and the interpolation error of the 2.5 meV table (~1e-9 in qp*a, i.e. ~1e-3
    of the linewidth) would show up in the full - PPA difference.
    """
    E = np.arange(E_lo, E_hi + dE/2, dE)
    branches = []
    for br in load_PPA_file(m, label, path, a):
        E_b = E[(E >= br['E_min']) & (E <= br['E_max'])]
        if len(E_b) < 4:
            continue
        vals = [pole_and_residues_S21(m, complex(br['qp_of_E'](e)), e/aux, epsi1, a) for e in E_b]
        qp, Rpp, Rsp = (np.array(v) for v in zip(*vals))
        branches.append(_branch_dict(br['branch'], E_b, qp, Rpp, Rsp))
    return branches


def crossing_energies(PPA_branches, beta, a=a_cyl, Npts=4000):
    """
    Phase-matching energies (eV) where the electron line q = omega/v crosses the branches,
    Re qp(E) = E/(hb c beta).  Returns a sorted list of (E*, branch).
    """
    out = []
    for br in PPA_branches:
        E = np.linspace(br['E_min'], br['E_max'], Npts)
        h = np.real(br['qp_of_E'](E)) - E/(aux*beta)
        for i in np.where(np.sign(h[:-1])*np.sign(h[1:]) < 0)[0]:
            Es = brentq(lambda x: float(np.real(br['qp_of_E'](x))) - x/(aux*beta), E[i], E[i + 1], xtol=1e-12)
            out.append((Es, br['branch']))
    return sorted(out)
