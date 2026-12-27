#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2026

PPA data for the hybrid (m >= 1) guided modes of the dielectric cylinder
(m >= 1 analogue of qp(E) and Rp(E) = residue_part_PPA used for m = 0).

For every branch of hybrid_modes_m<m>_energy_qa<label>.txt (the dispersion
relation found by minimizing |det M_qm| on the real (q, E) plane; for m = 0, where
there is no such file, the branches are seeded by a scan of the TM block at
E_max_PPA) this script finds, at each real energy E,

  - the complex pole q_p(E) of the Fresnel coefficients of Eq. (S21a), i.e. the
    complex zero of det M_qm (Eq. S21b) close to the real branch (Newton in q);
  - the residues of r_qmpp and r_qmsp at that pole,
        r_qmpp(q) ~ R_pp/(q - q_p),    r_qmsp(q) ~ R_sp/(q - q_p)   (q -> q_p),
    computed with a small circular contour around q_p.

The branches of the dispersion file stop at q*R = 4 (edge of the scanned window)
and start slightly above their cutoffs; here they are continued in energy down to
the cutoff and up to E_max_PPA, so that every crossing of the
electron line below E_max_PPA is included.

Exact symmetries of Eqs. (S21b,c), used by the field codes:
    r_qmpp(-q) =  r_qmpp(q),   r_qmsp(-q) = -r_qmsp(q)
      -> the pole at -q_p has residue -R_pp (pp) and +R_sp (sp)
    r_{q,-m,pp} = r_{qmpp},    r_{q,-m,sp} = -r_{qmsp}   (same poles for +-m)

Output (per m):
  - PPA_poles_residues_m<m><label>.txt, columns
        branch  energy(eV)  Re(qp*R)  Im(qp*R)  Re(Rpp*R)  Im(Rpp*R)  Re(Rsp*R)  Im(Rsp*R)
    with R the radius of the cylinder (same convention as the other files, so
    q_p = (qp*R)/R and R_pp = (Rpp*R)/R are in 1/microns)
  - PPA_check_m<m><label>.png (m >= 1) : |r_qmsp|, |r_qmpp| on the electron line from
    fresnel_coeff_m<m>_electron_line<label>.txt vs the pole term of each crossing branch
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import special
import os

pwd = os.path.dirname(os.path.abspath(__file__))

# %%

# constants (same values as global_constants.constants())
hb = 6.582119569e-16          # hbar in eV*s
c = 2.99792458e14             # speed of light in microns/s
aux = hb * c                  # eV*micron
mu1, mu2 = 1, 1
epsi2 = 1

# %%

print("Defining the parameters (must be the same as in hybrid_modes_m_ge1_energy_qR_det_fresnel.py)")

beta = 0.7                    # only used for the label and for the electron-line check
R_nano = 200
R_microns = R_nano * 1e-3

im_epsi1 = 1 * 1e-5
re_epsi1 = 12.25
epsi1 = re_epsi1 + 1j * im_epsi1

list_m = [0, 1, 2, 3]        # m = 0: TM (p) block of the same matrix

label_info = '_Re_epsi1_%.2f_Im_epsi1_%.1e_R%inm_beta%.2f' % (re_epsi1, im_epsi1, R_nano, beta)

E_max_PPA = 3.5               # eV, continue every branch up to this energy
E_min_PPA = 0.1               # eV, and down to its cutoff (or this energy)
dE_PPA = 2.5e-3               # eV, energy step of the PPA table
N_contour = 64                # points of the circle used for the residues

# %%

delta = 1e-15


def wavevectors(qa, hbw):
    """Same as in hybrid_modes_m_ge1_energy_qR_det_fresnel.py (qa may be complex)."""
    qa = np.asarray(qa, dtype=complex)
    hbw = np.asarray(hbw, dtype=float)
    ka = (hbw / aux) * R_microns
    k1a = np.sqrt(epsi1 * mu1) * ka
    u1 = np.sqrt(epsi1 * mu1 * ka**2 - qa**2 + 1j * delta)
    u0 = np.sqrt(epsi2 * mu2 * ka**2 - qa**2 + 1j * delta)
    u0 = np.where(np.imag(u0) < 0, -u0, u0)
    u1 = np.where(np.imag(u1) < 0, -u1, u1)
    return ka, k1a, u1, u0


def bessel_JH(m, u1, u0):
    J = special.jv(m, u1)
    Jp = special.jv(m - 1, u1) - (m / u1) * J
    H = special.hankel1(m, u0)
    Hp = special.hankel1(m - 1, u0) - (m / u0) * H
    return J, Jp, H, Hp


def M_qm_and_S(m, qa, hbw):
    """Matrix of Eq. (S21b) and source of Eq. (S21c), lengths multiplied by the radius."""
    ka, k1a, u1, u0 = wavevectors(qa, hbw)
    qa = np.asarray(qa, dtype=complex)
    se = np.sqrt(epsi1)
    J1, J1p, H0, H0p = bessel_JH(m, u1, u0)
    J0 = special.jv(m, u0)
    J0p = special.jv(m - 1, u0) - (m / u0) * J0
    z = np.zeros(np.broadcast(ka, qa).shape, dtype=complex)
    row1 = [se * u1 / k1a * J1 + z,        -u0 / ka * H0 + z,          z,                       z]
    row2 = [J1p + z,                       -H0p + z,                   m * qa / (k1a * u1) * J1 + z, -m * qa / (ka * u0) * H0 + z]
    row3 = [z,                             z,                          u1 / k1a * J1 + z,       -u0 / ka * H0 + z]
    row4 = [se * m * qa / (k1a * u1) * J1 + z, -m * qa / (ka * u0) * H0 + z, se * J1p + z,      -H0p + z]
    M = np.moveaxis(np.array([row1, row2, row3, row4]), [0, 1], [-2, -1])
    S = np.moveaxis(np.array([z, m * qa / (ka * u0) * J0 + z, u0 / ka * J0 + z, J0p + z]), 0, -1)
    return M, S


def det_M(m, qa, hbw):
    M, _ = M_qm_and_S(m, qa, hbw)
    if m == 0:        # block diagonal: only the TM (p) block has poles of r_q0pp (r_q0sp = 0)
        return np.linalg.det(M[..., 2:, 2:])
    return np.linalg.det(M)


def det_M_norm(m, qa, hbw):
    """det M with the columns divided by J_m(Q1 a), H_m(Q0 a) (same zeros, O(1) entries)."""
    M, _ = M_qm_and_S(m, qa, hbw)
    ka, k1a, u1, u0 = wavevectors(qa, hbw)
    J, _, H, _ = bessel_JH(m, u1, u0)
    Mn = M / np.stack([J, H, J, H], axis=-1)[..., None, :]
    return np.linalg.det(Mn[..., 2:, 2:]) if m == 0 else np.linalg.det(Mn)


def fresnel_qm(m, qa, hbw):
    """[A_qmsp, r_qmsp, A_qmpp, r_qmpp] = M^-1 . S  (Eq. S21a) at any complex qa."""
    M, S = M_qm_and_S(m, qa, hbw)
    X = np.linalg.solve(M, S[..., None])[..., 0]
    return X[..., 0], X[..., 1], X[..., 2], X[..., 3]


# %%

def pole_newton(m, qa0, E, tol=1e-13, itmax=40):
    """Complex zero of det M_qm(qa) at fixed real energy E, starting from qa0."""
    q = complex(qa0)
    for _ in range(itmax):
        h = 1e-7 * max(1.0, abs(q))
        f = det_M(m, q, E)
        fp = (det_M(m, q + h, E) - det_M(m, q - h, E)) / (2 * h)
        dq = f / fp
        q = q - dq
        if abs(dq) < tol:
            return q, True
    return q, False


def residues_contour(m, qpa, E, rho):
    """(1/2 pi i) \\oint r(qa) d(qa) on a circle of radius rho around qpa (trapezoidal
    rule on the circle, spectrally accurate).  Residues in the variable qa = q*R."""
    th = 2 * np.pi * np.arange(N_contour) / N_contour
    w = rho * np.exp(1j * th)
    _, r_sp, _, r_pp = fresnel_qm(m, qpa + w, E * np.ones(N_contour))
    return np.mean(r_pp * w), np.mean(r_sp * w)


def solve_pole(m, E, q0):
    """Newton from q0 at energy E + residues; None if it leaves the branch or the guided band."""
    ka = E / aux * R_microns
    qpa, ok = pole_newton(m, q0, E)
    # same branch, inside the guided band ka < Re(qp) < sqrt(eps) ka, not on the light line
    if (not ok) or abs(qpa - q0) > 0.05 or qpa.imag < 0 or \
            not (ka * (1 + 1e-5) < qpa.real < np.sqrt(re_epsi1) * ka):
        return None
    rho = min(1e-3, 0.25 * (qpa.real - ka))
    Rpp_a, Rsp_a = residues_contour(m, qpa, E, rho)
    Rpp_b, Rsp_b = residues_contour(m, qpa, E, 0.5 * rho)       # stability of the contour
    if abs(Rpp_a - Rpp_b) > 1e-6 * abs(Rpp_a) + 1e-12 or abs(Rsp_a - Rsp_b) > 1e-6 * abs(Rsp_a) + 1e-12:
        print('    warning: residue not converged at E = %.4f eV (m = %i)' % (E, m))
    return (E, qpa, Rpp_a, Rsp_a)


def continue_down(m, out):
    """Continue a branch (list of solutions, increasing E) down towards its cutoff."""
    low = []
    E = out[0][0] - dE_PPA
    while E > E_min_PPA:
        if len(low) >= 2:
            q0 = 2 * low[-1][1] - low[-2][1]
        elif len(low) == 1:
            q0 = 2 * low[-1][1] - out[0][1]
        elif len(out) >= 2:
            q0 = 2 * out[0][1] - out[1][1]
        else:
            q0 = out[0][1]
        r = solve_pole(m, E, q0)
        if r is None:
            break
        low.append(r)
        E -= dE_PPA
    return low[::-1] + out


def PPA_branch(m, qa_br, E_br):
    """Continue one branch in energy from its first point up to E_max_PPA, and
    down towards its cutoff (the dispersion file starts slightly above it).
    Inside the range of the dispersion file the real branch is the initial guess;
    outside it the pole is extrapolated linearly from the two previous ones."""
    srt = np.argsort(E_br)
    qa_br, E_br = qa_br[srt], E_br[srt]
    out = []
    for E in np.arange(E_br[0], E_max_PPA + 1e-12, dE_PPA):
        if E <= E_br[-1]:
            q0 = np.interp(E, E_br, qa_br)
        elif len(out) >= 2:
            q0 = 2 * out[-1][1] - out[-2][1]
        else:
            break
        r = solve_pole(m, E, q0)
        if r is None:
            break
        out.append(r)
    return continue_down(m, out) if len(out) >= 1 else out


def scan_poles(m, E):
    """All the guided poles at energy E: minima of |det M~| on a qa grid that hugs the
    light line (log spacing) and covers the guided band, refined with Newton."""
    ka = E / aux * R_microns
    t = np.concatenate([np.logspace(-7, -2, 600), np.linspace(1e-2, np.sqrt(re_epsi1) - 1 - 1e-4, 6000)])
    qa = ka * (1 + t)
    v = np.abs(det_M_norm(m, qa, E * np.ones(len(qa))))
    idx = np.where((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:]))[0] + 1
    poles = []
    for i in idx:
        r = solve_pole(m, E, qa[i])
        if r is not None and abs(r[2]) + abs(r[3]) > 1e-12 and all(abs(r[1] - p[1]) > 1e-8 for p in poles):
            poles.append(r)
    return poles


# %%

print('Computing the complex poles and the residues for each branch')

os.chdir(pwd)
PPA = {}
for m in list_m:
    PPA[m] = {}
    fdisp = 'hybrid_modes_m%i_energy_qa' % m + label_info + '.txt'
    if not os.path.exists(fdisp):
        # no dispersion file (m = 0): every branch below E_max_PPA also exists at E_max_PPA,
        # so the poles found there are continued down to their cutoffs
        # (branch 1 = largest qp = lowest cutoff, e.g. TM01)
        seeds = sorted(scan_poles(m, E_max_PPA), key=lambda r: -r[1].real)
        for ib, seed in enumerate(seeds, start=1):
            PPA[m][ib] = continue_down(m, [seed])
            E_out = np.array([o[0] for o in PPA[m][ib]])
            qp_out = np.array([o[1] for o in PPA[m][ib]])
            print('  m = %i, branch %i : E = %.3f - %.3f eV, %i pts (seeded by a scan at %.2f eV), Im(qp R) in [%.1e, %.1e]'
                  % (m, ib, E_out[0], E_out[-1], len(E_out), E_max_PPA, qp_out.imag.min(), qp_out.imag.max()))
        continue
    disp = np.loadtxt(fdisp)
    for ib in np.unique(disp[:, 0]).astype(int):
        sel = disp[:, 0] == ib
        out = PPA_branch(m, disp[sel, 1], disp[sel, 2])
        PPA[m][ib] = out
        E_out = np.array([o[0] for o in out])
        qp_out = np.array([o[1] for o in out])
        # consistency with the real dispersion branch (inside the range of the file)
        inside = (E_out >= disp[sel, 2].min()) & (E_out <= disp[sel, 2].max())
        dq = np.max(np.abs(qp_out[inside].real - np.interp(E_out[inside], np.sort(disp[sel, 2]),
                                                            disp[sel, 1][np.argsort(disp[sel, 2])])))
        print('  m = %i, branch %i : E = %.3f - %.3f eV, %i pts, max|Re(qp R) - branch| = %.1e, Im(qp R) in [%.1e, %.1e]'
              % (m, ib, E_out[0], E_out[-1], len(out), dq, qp_out.imag.min(), qp_out.imag.max()))

# %%

print('Saving the PPA data')

for m in list_m:
    rows = []
    for ib, out in PPA[m].items():
        for E, qpa, Rpp_a, Rsp_a in out:
            rows.append([ib, E, qpa.real, qpa.imag, Rpp_a.real, Rpp_a.imag, Rsp_a.real, Rsp_a.imag])
    rows = np.array(rows)
    info_title = ('PPA of the hybrid modes of dielectric wg with R = %i nm, m = %i: complex pole qp of '
                  'r_qmpp, r_qmsp (det M_qm = 0, Eq. S21b) and residues r_qmpp ~ Rpp/(q-qp), '
                  'r_qmsp ~ Rsp/(q-qp); at -qp the residues are -Rpp and +Rsp' % (R_nano, m))
    header = ('branch     energy (eV)     Re(qp*R)     Im(qp*R)     Re(Rpp*R)     Im(Rpp*R)     '
              'Re(Rsp*R)     Im(Rsp*R)\n' + info_title)
    np.savetxt('PPA_poles_residues_m%i' % m + label_info + '.txt', rows,
               fmt='%1.11e', delimiter='\t', header=header)

# %%

print('Check: Fresnel coefficients on the electron line (file) vs PPA')

tamfig = [4.1, 3]
tamletra = 13
tamtitle = 10
tamnum = 11
tamlegend = 10
labelpady = 2
labelpadx = 3
pad = 3
dpi = 500

def plot_fresnel_check(m, ffres):
    """|r_qmsp|, |r_qmpp| of the electron-line file vs the pole term of each crossing branch."""
    d = np.loadtxt(ffres)
    E_f, qa_f = d[:, 0], d[:, 1]
    r_sp_f = d[:, 4] + 1j * d[:, 5]
    r_pp_f = d[:, 8] + 1j * d[:, 9]
    plt.figure(figsize=tamfig)
    plt.title(r'$m = %i$, $q = \omega/v$' % m, fontsize=tamtitle)
    plt.semilogy(E_f, np.abs(r_sp_f), '-', color='C0', lw=1.5, label=r'$|r_{qmsp}|$ file')
    plt.semilogy(E_f, np.abs(r_pp_f), '-', color='C3', lw=1.5, label=r'$|r_{qmpp}|$ file')
    # PPA close to each crossing: pole term R/(q_e - q_p) of the crossing branch.
    # (Far from the crossings a pole term is not meant to reproduce r itself: for well
    # confined modes r and its residues are exponentially large, because r multiplies
    # H_m(Q0 R) H_m(Q0 R0); the pole terms of the field use the Hankels at the pole.)
    first = True
    for ib, out in PPA[m].items():
        E_b = np.array([o[0] for o in out])
        if len(E_b) < 4:
            continue
        qp_b = np.array([o[1] for o in out])
        h = qp_b.real - E_b / aux * R_microns / beta
        for i in np.where(np.sign(h[:-1]) * np.sign(h[1:]) < 0)[0]:
            E_star = E_b[i] - h[i] * (E_b[i + 1] - E_b[i]) / (h[i + 1] - h[i])
            win = (np.abs(E_f - E_star) < 0.08) & (E_f >= E_b[0]) & (E_f <= E_b[-1])
            Ew, qaw = E_f[win], qa_f[win]
            qpa = np.interp(Ew, E_b, qp_b.real) + 1j * np.interp(Ew, E_b, qp_b.imag)
            Rpp = np.interp(Ew, E_b, [o[2].real for o in out]) + 1j * np.interp(Ew, E_b, [o[2].imag for o in out])
            Rsp = np.interp(Ew, E_b, [o[3].real for o in out]) + 1j * np.interp(Ew, E_b, [o[3].imag for o in out])
            plt.semilogy(Ew, np.abs(Rsp / (qaw - qpa)), '--', color='k', lw=0.9, label='PPA pole' if first else None)
            plt.semilogy(Ew, np.abs(Rpp / (qaw - qpa)), '--', color='k', lw=0.9)
            first = False
    plt.xlabel(r'$\hbar\omega$ (eV)', fontsize=tamletra, labelpad=labelpadx)
    plt.ylabel(r'$|r_{qm\sigma p}|$', fontsize=tamletra, labelpad=labelpady)
    plt.tick_params(labelsize=tamnum, length=2, width=1, direction="in", which='both', pad=pad)
    plt.legend(loc='lower right', fontsize=tamlegend - 2, frameon=0, handlelength=1.2, labelspacing=0.1)
    plt.savefig('PPA_check_m%i' % m + label_info + '.png', format='png',
                bbox_inches='tight', pad_inches=0.09, dpi=dpi)
    plt.close()


for m in list_m:
    ffres = 'fresnel_coeff_m%i_electron_line' % m + label_info + '.txt'
    if os.path.exists(ffres):           # (there is no electron-line file for m = 0)
        plot_fresnel_check(m, ffres)


    # quantitative check at the crossings (poles of the file): exact r on the electron line
    # at the crossing energy E* vs the PPA pole, (qe - qp) r / R_res -> 1
    for ib, out in PPA[m].items():
        E_b = np.array([o[0] for o in out])
        qp_re = np.array([o[1].real for o in out])
        h = qp_re - E_b / aux * R_microns / beta          # Re(qp) - q_e : zero at a crossing
        for i in np.where(np.sign(h[:-1]) * np.sign(h[1:]) < 0)[0]:
            E_star = E_b[i] - h[i] * (E_b[i + 1] - E_b[i]) / (h[i + 1] - h[i])
            for _ in range(6):                           # refine E*: Re qp(E*) = q_e(E*)
                qpa, _ = pole_newton(m, np.interp(E_star, E_b, qp_re), E_star)
                qpa2, _ = pole_newton(m, qpa, E_star + 1e-6)
                h1 = qpa.real - E_star / aux * R_microns / beta
                h2 = qpa2.real - (E_star + 1e-6) / aux * R_microns / beta
                E_star = E_star - h1 * 1e-6 / (h2 - h1)
            qpa, _ = pole_newton(m, qpa, E_star)
            rho = min(1e-3, 0.25 * (qpa.real - E_star / aux * R_microns))
            Rpp, Rsp = residues_contour(m, qpa, E_star, rho)
            qe_a = E_star / aux * R_microns / beta
            _, r_sp_e, _, r_pp_e = fresnel_qm(m, qe_a, E_star)
            print('  m = %i, branch %i crosses q = omega/v at E = %.5f eV : |Rpp R| = %.2e, |Rsp R| = %.2e, '
                  '(qe - qp) r/R_res = %.6f, %.6f (pp, sp)'
                  % (m, ib, E_star, abs(Rpp), abs(Rsp), ((qe_a - qpa) * r_pp_e / Rpp).real,
                     ((qe_a - qpa) * r_sp_e / Rsp).real if abs(Rsp) > 0 else np.nan))
