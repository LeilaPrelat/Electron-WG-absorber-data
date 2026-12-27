#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2026

@author: lprelat

Eq. (19) for the azimuthal orders m >= 1: induced field in the vacuum (R > a) at the
point (R, phi, z) created by the electron (velocity v = beta c along z, radial position
x_e(tau), azimuth phi_e).  Same structure as E_temporal_field_with_PPA_medium2.py, now
with three components (R, phi, z), the sum over the branches of order m and the sum of
the orders +m and -m:

  Eind_PPA_spectrum_vectorized_medium2_m
      PPA with the window [-T, T]: pole +qp for tau < z/v and pole -qp for tau > z/v,
      valid for any x_e(tau)                  [PPA_poles_residues_m<m><label>.txt]
  Eind_electron_line_spectrum_medium2_m
      straight trajectory (x_e = const) and infinite window: the tau-integral forces
      q = omega/v, exact r_qmpp, r_qmsp       [fresnel_coeff_m<m>_electron_line<label>.txt]
  Eind_PPA_electron_line_spectrum_medium2_m
      the same limit with the PPA (T -> infinity), to compare PPA vs exact
  Eind_full_spectrum_vectorized_medium2_m
      full numerics for any x_e(tau): exact guided-pole part (= PPA terms, tau-integrated with
      the actual trajectory) + exact non-pole remainder (Eind_remainder_spectrum_medium2_m),
      checked by brute force with Eind_remainder_bruteforce_medium2_m

All of them return E(omega)*pi*beta*conv, as Eind_PPA_spectrum_vectorized_medium2.
The total induced field is the m = 0 term (your m = 0 code) + the sum over m >= 1.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from electric_field_PPA_aux_m import aux, c, a_cyl, label_files, fresnel_coeff_of_E, load_PPA_file
from electric_field_PPA_aux_m import f_eq19b_pole_plus_medium2_m_vec, f_eq19b_pole_minus_medium2_m_vec
from electric_field_PPA_aux_m import f_electron_line_medium2_m, f_PPA_electron_line_medium2_m
from electric_field_PPA_aux_m import fresnel_coeff_S21, epsi1_files, f_eq19a_integrand_medium2_m
from scipy.special import exp1

pwd = os.path.dirname(os.path.abspath(__file__))
trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz

#%%

eps0 = 8.8541878128e-12
e_SI = 1.602176634e-19
ke   = 1/(4*np.pi*eps0)

# If your f_eq19b_analytic uses e as "one electron charge" (dimensionless), use this:
conv_eunit_per_um2_to_Vm = ke * e_SI * 1e12

e_gaussian = 4.803*1e-10  ## statcoulombs (esu)
# Conversion from (1 e / um^2) to (statV / cm)
conv_eunit_per_um2_to_gaussian = e_gaussian * 1e8


def _on_grid(x_e, tau):
    """x_e in microns: a constant, a callable x_e(tau), or an array with the length of tau."""
    if callable(x_e):
        return np.asarray(x_e(tau), dtype=float)
    x_e = np.asarray(x_e, dtype=float)
    if x_e.ndim == 0:
        return np.full(len(tau), float(x_e))
    if len(x_e) != len(tau):
        raise ValueError("x_e array must have the length of its tau grid (%i)" % len(tau))
    return x_e


def _orders(m, sum_pm_m):
    """(order, sign of r_qmsp): r_{q,-m,pp} = r_qmpp and r_{q,-m,sp} = -r_qmsp, same poles."""
    return [(m, 1.0), (-m, -1.0)] if (sum_pm_m and m != 0) else [(m, 1.0)]


# -----------------------------
# Eq. (19) for order m: build E(omega) by tau-integration of f_{omega tau} using PPA
# -----------------------------
def Eind_PPA_spectrum_vectorized_medium2_m(energy_list_eV, beta, R, phi, z, phi_e,
                                           x_e_tau_left, x_e_tau_right, T, Ntau,
                                           m, PPA_branches, units="SI", sum_pm_m=True):
    """
    Parameters
    ----------
    energy_list_eV : energies in eV
    beta : v/c
    R, phi, z : observation point (R, z in microns, R > a)
    phi_e : azimuth of the electron
    x_e_tau_left, x_e_tau_right : x_e(tau) in microns for tau < z/v and tau > z/v
        (arrays with the lengths of tau_left, tau_right, or a constant, or a callable)
    T : window [-T, T] in seconds, T > z/v
    Ntau : number of tau points
    m : azimuthal order (m >= 1)
    PPA_branches : load_PPA_file(m) (branches with qp_of_E, Rpp_of_E, Rsp_of_E)
    sum_pm_m : True -> orders +m and -m (the full |m| contribution)
    Returns
    -------
    energy_list_eV, E_R, E_phi, E_z (same normalization as Eind_PPA_spectrum_vectorized_medium2)
    """
    energy_list_eV = np.atleast_1d(np.asarray(energy_list_eV, dtype=float))
    omegac_list = energy_list_eV / aux
    omega_list = omegac_list * c

    E_omega_R = np.zeros_like(omegac_list, dtype=complex)
    E_omega_phi = np.zeros_like(omegac_list, dtype=complex)
    E_omega_z = np.zeros_like(omegac_list, dtype=complex)

    t_cut = z/(beta*c)
    if T <= t_cut:
        raise ValueError(f"T must be > z/(beta*c) = {t_cut:.3e} s. Got T = {T:.3e} s")

    Ntau_left = int(Ntau * (t_cut - (-T)) / (2*T))
    Ntau_right = Ntau - Ntau_left
    tau_left = np.linspace(-T, t_cut, Ntau_left, endpoint=True)     # tau < z/v  -> +qp pole
    tau_right = np.linspace(t_cut, T, Ntau_right, endpoint=True)    # tau > z/v  -> -qp pole
    ## both grids contain t_cut (separate trapz, so no interval is skipped)

    x_e_left = _on_grid(x_e_tau_left, tau_left)
    x_e_right = _on_grid(x_e_tau_right, tau_right)

    for i in range(len(energy_list_eV)):
        E_eV = energy_list_eV[i]
        omegac = omegac_list[i]
        omega = omega_list[i]

        phase_left = np.exp(1j * omega * tau_left)
        phase_right = np.exp(1j * omega * tau_right)

        for br in PPA_branches:                       # sum over the branches of order m
            qp = br['qp_of_E'](E_eV)
            if not np.isfinite(qp):                   # branch absent at this energy
                continue
            Rpp = br['Rpp_of_E'](E_eV)
            Rsp = br['Rsp_of_E'](E_eV)

            for mm, sgn in _orders(m, sum_pm_m):
                fl = f_eq19b_pole_plus_medium2_m_vec(omegac, beta, R, phi, z, tau_left, x_e_left,
                                                     phi_e, mm, qp, Rpp, sgn*Rsp)
                fr = f_eq19b_pole_minus_medium2_m_vec(omegac, beta, R, phi, z, tau_right, x_e_right,
                                                      phi_e, mm, qp, Rpp, sgn*Rsp)
                E_omega_R[i] += trapz(fl[0]*phase_left, tau_left) + trapz(fr[0]*phase_right, tau_right)
                E_omega_phi[i] += trapz(fl[1]*phase_left, tau_left) + trapz(fr[1]*phase_right, tau_right)
                E_omega_z[i] += trapz(fl[2]*phase_left, tau_left) + trapz(fr[2]*phase_right, tau_right)

    conv_factor = conv_eunit_per_um2_to_gaussian if units == "gaussian" else conv_eunit_per_um2_to_Vm
    extra_factor = np.pi * beta

    return (energy_list_eV, E_omega_R * extra_factor * conv_factor,
            E_omega_phi * extra_factor * conv_factor, E_omega_z * extra_factor * conv_factor)


# -----------------------------
# Straight trajectory (x_e = const), infinite window: q = omega/v, Fresnel file
# -----------------------------
def Eind_electron_line_spectrum_medium2_m(energy_list_eV, beta, R, phi, z, x_e, phi_e,
                                          m, rpp_of_E, rsp_of_E, units="SI", sum_pm_m=True):
    """
    Same parameters as Eind_PPA_spectrum_vectorized_medium2_m, with x_e constant and
    rpp_of_E, rsp_of_E = fresnel_coeff_of_E(m)[:2] (beta must be the beta of that file).
    Returns energy_list_eV, E_R, E_phi, E_z (same normalization)
    """
    energy_list_eV = np.atleast_1d(np.asarray(energy_list_eV, dtype=float))
    omegac_list = energy_list_eV / aux
    rpp = rpp_of_E(energy_list_eV)
    rsp = rsp_of_E(energy_list_eV)

    E_omega_R, E_omega_phi, E_omega_z = 0, 0, 0
    for mm, sgn in _orders(m, sum_pm_m):
        fR, fPhi, fZ = f_electron_line_medium2_m(omegac_list, beta, R, phi, z, x_e, phi_e, mm, rpp, sgn*rsp)
        E_omega_R, E_omega_phi, E_omega_z = E_omega_R + fR, E_omega_phi + fPhi, E_omega_z + fZ

    conv_factor = conv_eunit_per_um2_to_gaussian if units == "gaussian" else conv_eunit_per_um2_to_Vm
    extra_factor = np.pi * beta

    return (energy_list_eV, E_omega_R * extra_factor * conv_factor,
            E_omega_phi * extra_factor * conv_factor, E_omega_z * extra_factor * conv_factor)


def Eind_PPA_electron_line_spectrum_medium2_m(energy_list_eV, beta, R, phi, z, x_e, phi_e,
                                              m, PPA_branches, units="SI", sum_pm_m=True):
    """
    PPA version of Eind_electron_line_spectrum_medium2_m (x_e constant, T -> infinity),
    summed over the branches.  Returns energy_list_eV, E_R, E_phi, E_z
    """
    energy_list_eV = np.atleast_1d(np.asarray(energy_list_eV, dtype=float))
    omegac_list = energy_list_eV / aux

    E_omega_R = np.zeros_like(omegac_list, dtype=complex)
    E_omega_phi = np.zeros_like(omegac_list, dtype=complex)
    E_omega_z = np.zeros_like(omegac_list, dtype=complex)

    for br in PPA_branches:
        qp = br['qp_of_E'](energy_list_eV)
        ok = np.isfinite(qp)
        if not np.any(ok):
            continue
        Rpp = br['Rpp_of_E'](energy_list_eV[ok])
        Rsp = br['Rsp_of_E'](energy_list_eV[ok])
        for mm, sgn in _orders(m, sum_pm_m):
            fR, fPhi, fZ = f_PPA_electron_line_medium2_m(omegac_list[ok], beta, R, phi, z, x_e, phi_e,
                                                         mm, qp[ok], Rpp, sgn*Rsp)
            E_omega_R[ok] += fR
            E_omega_phi[ok] += fPhi
            E_omega_z[ok] += fZ

    conv_factor = conv_eunit_per_um2_to_gaussian if units == "gaussian" else conv_eunit_per_um2_to_Vm
    extra_factor = np.pi * beta

    return (energy_list_eV, E_omega_R * extra_factor * conv_factor,
            E_omega_phi * extra_factor * conv_factor, E_omega_z * extra_factor * conv_factor)


# -----------------------------
# Full numerics
#   f_{omega tau} = int dq/2pi e^{iqs} F(q) with F = F_pole + F_rem exactly, F_pole = the
#   +-qp pole terms of every branch.  int F_pole = the PPA pole terms (exact); F_rem is smooth
#   in q (no poles), so its inverse FT is localized within ~(x_e - a) + (R - a) of s = 0, i.e.
#   around the passage time tau* = z/v; the tau-integral of that localized part only samples
#   x_e(tau*) and gives the electron-line value of F_rem at q = omega/v.
# -----------------------------
def Eind_electron_line_exact_spectrum_medium2_m(energy_list_eV, beta, R, phi, z, x_e, phi_e, m,
                                                units="SI", sum_pm_m=True, epsi1=epsi1_files, a=a_cyl):
    """
    Straight trajectory (x_e constant), infinite window, with the exact r_qmpp, r_qmsp of
    fresnel_coeff_S21 on q = omega/v (no data file needed: any beta, also m = 0).
    Returns energy_list_eV, E_R, E_phi, E_z
    """
    rpp_of_E = lambda E: fresnel_coeff_S21(m, np.asarray(E)/aux/beta, np.asarray(E)/aux, epsi1, a)[0]
    rsp_of_E = lambda E: fresnel_coeff_S21(m, np.asarray(E)/aux/beta, np.asarray(E)/aux, epsi1, a)[1]
    return Eind_electron_line_spectrum_medium2_m(energy_list_eV, beta, R, phi, z, x_e, phi_e,
                                                 m, rpp_of_E, rsp_of_E, units, sum_pm_m)


def Eind_remainder_spectrum_medium2_m(energy_list_eV, beta, R, phi, z, x_e_star, phi_e, m, PPA_branches,
                                      units="SI", sum_pm_m=True, epsi1=epsi1_files, a=a_cyl):
    """
    Non-pole part of E(omega) (radiation continuum + near field of the electron): exact minus
    PPA on the electron line, at the electron position x_e_star = x_e(z/v) when it crosses the
    observation plane.  Returns energy_list_eV, E_R, E_phi, E_z (same normalization)
    """
    E, eR, ePhi, eZ = Eind_electron_line_exact_spectrum_medium2_m(energy_list_eV, beta, R, phi, z, x_e_star,
                                                                  phi_e, m, units, sum_pm_m, epsi1, a)
    _, pR, pPhi, pZ = Eind_PPA_electron_line_spectrum_medium2_m(energy_list_eV, beta, R, phi, z, x_e_star,
                                                                phi_e, m, PPA_branches, units, sum_pm_m)
    return E, eR - pR, ePhi - pPhi, eZ - pZ


def Eind_full_spectrum_vectorized_medium2_m(energy_list_eV, beta, R, phi, z, phi_e,
                                           x_e_tau_left, x_e_tau_right, T, Ntau,
                                           m, PPA_branches, units="SI", sum_pm_m=True,
                                           epsi1=epsi1_files, a=a_cyl, return_parts=False):
    """
    Full numerics for any trajectory: guided poles with the exact residues, tau-integrated
    with the actual x_e(tau) (= Eind_PPA_spectrum_vectorized_medium2_m), plus the exact
    non-pole remainder (Eind_remainder_spectrum_medium2_m at x_e(z/v)).
    Same parameters as Eind_PPA_spectrum_vectorized_medium2_m (pass x_e as a callable x_e(tau)
    or as arrays on its tau grids).
    Returns energy_list_eV, E_R, E_phi, E_z  (and the PPA and remainder parts if return_parts)
    """
    t_cut = z/(beta*c)
    Ntau_left = int(Ntau * (t_cut - (-T)) / (2*T))
    tau_left = np.linspace(-T, t_cut, Ntau_left, endpoint=True)
    x_e_star = _on_grid(x_e_tau_left, tau_left)[-1]              # x_e(z/v)

    E, pR, pPhi, pZ = Eind_PPA_spectrum_vectorized_medium2_m(energy_list_eV, beta, R, phi, z, phi_e,
                                                            x_e_tau_left, x_e_tau_right, T, Ntau,
                                                            m, PPA_branches, units, sum_pm_m)
    _, rR, rPhi, rZ = Eind_remainder_spectrum_medium2_m(E, beta, R, phi, z, x_e_star, phi_e, m,
                                                        PPA_branches, units, sum_pm_m, epsi1, a)
    if return_parts:
        return E, pR + rR, pPhi + rPhi, pZ + rZ, (pR, pPhi, pZ), (rR, rPhi, rZ)
    return E, pR + rR, pPhi + rPhi, pZ + rZ


def _pole_tails(sigma, p, Q):
    """int_{|x| > Q} dx e^{i x sigma}/(x - p)  (sigma != 0), exponential integrals."""
    return np.exp(1j*p*sigma)*(exp1(-1j*(Q - p)*sigma) - exp1(1j*(Q + p)*sigma))


def Eind_remainder_bruteforce_medium2_m(E_eV, beta, R, phi, z, phi_e, x_e_of_tau, m, PPA_branches,
                                        s_cut=6.0, ds=2e-3, dqR=None, qR_max=None, units="SI",
                                        sum_pm_m=True, epsi1=epsi1_files, a=a_cyl, chunk=64):
    """
    Brute-force check of the non-pole remainder at ONE energy, for the actual trajectory:
    for every tau with |z - v tau| < s_cut, the q-integral of the exact integrand (exact r(q)
    from fresnel_coeff_S21 on a q-grid, x_e = x_e(tau)) minus its pole part (the pole terms are
    subtracted on the grid, their tails beyond |qR| = qR_max are added back analytically), then
    the tau-integral with e^{i omega tau}.  Compare with
    Eind_remainder_spectrum_medium2_m(E_eV, ..., x_e_star = x_e(z/v), ...).
    The remainder has slowly decaying radiation tails in s, so the brute force converges to the
    fast value only as ~1/s_cut (for m = 1, 5 meV from the crossing: 30%, 10%, 4% off for
    s_cut = 1, 3, 6 microns); the truncation, not the trajectory, sets the difference.
    Parameters: s_cut, ds (microns): window and step in s = z - v tau; dqR: q-step (in qR,
    default 1.2 R/s_cut); qR_max: end of the q-grid (default 30 R/l, l = R + min x_e - 2a the
    near-field length).  Runtime ~2-3 min per energy and order for s_cut = 6 microns.
    Returns (E_R, E_phi, E_z) of the remainder at E_eV (same normalization)
    """
    omegac = E_eV/aux
    omega = omegac*c
    v = beta*c
    kR = omegac*R
    if dqR is None:
        dqR = 1.2*R/s_cut                                 # resolves e^{iqs} up to |s| = s_cut

    s = np.arange(-s_cut + ds/2, s_cut, ds)            # no node at s = 0
    tau = np.sort((z - s)/v)
    s = z - v*tau
    sigma = s/R
    x_e = np.asarray(x_e_of_tau(tau), dtype=float)
    if qR_max is None:
        ell = R + x_e.min() - 2*a
        qR_max = 30*R/ell

    # q-grid: graded around the branch points +-kR, uniform elsewhere
    g = np.logspace(-9, -1.5, 60)*kR
    q_in = np.arange(0.0, kR - g[-1], min(dqR, kR/60))
    q_out = np.arange(kR + g[-1], qR_max, dqR)
    q_pos = np.unique(np.concatenate([q_in, kR - g, kR + g, q_out, [qR_max]]))
    qR = np.concatenate([-q_pos[:0:-1], q_pos])
    rpp, rsp = fresnel_coeff_S21(m, qR/R, omegac, epsi1, a)

    poles = []
    for br in PPA_branches:
        qp = br['qp_of_E'](E_eV)
        if np.isfinite(qp):
            poles.append((complex(qp), complex(br['Rpp_of_E'](E_eV)), complex(br['Rsp_of_E'](E_eV))))

    rem = np.zeros((3, len(tau)), dtype=complex)
    for mm, sgn in _orders(m, sum_pm_m):
        for j0 in range(0, len(tau), chunk):
            sl = slice(j0, j0 + chunk)
            F = f_eq19a_integrand_medium2_m(omegac, beta, R, phi, z, tau[None, sl], x_e[None, sl], phi_e,
                                            mm, rpp[:, None], sgn*rsp[:, None], qR[:, None])
            F = [np.broadcast_to(Fc, (len(qR), len(tau[sl]))).copy() for Fc in F]
            e_q = np.exp(1j*qR[:, None]*sigma[None, sl])
            tails = np.zeros((3, len(tau[sl])), dtype=complex)
            for qp, Rpp, Rsp in poles:
                qpR = qp*R
                # qR-residues of the integrand (without the phase: tau = z/v) at +qp and -qp
                rho_p = f_eq19a_integrand_medium2_m(omegac, beta, R, phi, z, z/v, x_e[sl], phi_e,
                                                    mm, Rpp*R, sgn*Rsp*R, qpR)
                rho_m = f_eq19a_integrand_medium2_m(omegac, beta, R, phi, z, z/v, x_e[sl], phi_e,
                                                    mm, -Rpp*R, sgn*Rsp*R, -qpR)
                Tp = _pole_tails(sigma[sl], qpR, qR_max)
                Tm = _pole_tails(sigma[sl], -qpR, qR_max)
                for k in range(3):
                    F[k] -= e_q*(rho_p[k][None, :]/(qR[:, None] - qpR) + rho_m[k][None, :]/(qR[:, None] + qpR))
                    tails[k] += rho_p[k]*Tp + rho_m[k]*Tm
            for k in range(3):
                rem[k, sl] += (trapz(F[k], qR, axis=0) - tails[k])/(2*np.pi)

    phase = np.exp(1j*omega*tau)
    conv_factor = conv_eunit_per_um2_to_gaussian if units == "gaussian" else conv_eunit_per_um2_to_Vm
    return tuple(trapz(rem[k]*phase, tau)*np.pi*beta*conv_factor for k in range(3))


def check_PPA_tau_integration(m=1, E_center=0.63, beta=0.7, R=0.25, phi=0.3, z=2.0, x_e=0.3,
                              phi_e=0.0, extra_loss=0.2, T=1.0e-12, Ntau=40000):
    """
    Self-test of the tau-integration: adding extra_loss (1/micron) to Im(qp) kills the
    boundary terms at +-T, so the tau-integrated PPA must equal the analytic T -> infinity
    result of Eind_PPA_electron_line_spectrum_medium2_m.  Returns the max relative difference.
    """
    damped = [dict(br, qp_of_E=(lambda E, f=br['qp_of_E']: f(E) + 1j*extra_loss)) for br in load_PPA_file(m)]
    Es = E_center + np.linspace(-0.02, 0.02, 5)
    _, a1, b1, c1 = Eind_PPA_spectrum_vectorized_medium2_m(Es, beta, R, phi, z, phi_e, x_e, x_e, T, Ntau, m, damped)
    _, a2, b2, c2 = Eind_PPA_electron_line_spectrum_medium2_m(Es, beta, R, phi, z, x_e, phi_e, m, damped)
    return max(np.max(np.abs(u - w))/np.max(np.abs(w)) for u, w in [(a1, a2), (b1, b2), (c1, c2)])


#%%

if __name__ == "__main__":

    os.chdir(pwd)

    tamfig = [4.1, 3]
    tamletra = 13
    tamtitle = 10
    tamnum = 11
    tamlegend = 10
    labelpady = 2
    labelpadx = 3
    pad = 3
    dpi = 500

    # -----------------------------
    # Parameters (cylinder a = 0.2 um, eps1 = 12.25 + 1e-5 i: fixed by the data files)
    # -----------------------------
    list_m = [1, 2, 3]
    beta = 0.7          # MUST be the beta of fresnel_coeff_m<m>_electron_line<label>.txt
                        # (the PPA files do not depend on beta)
    R = 0.25            # observation point (e.g. the dipole), microns, R > a
    phi = 0.0
    z = 2.0             # microns
    x_e = 0.30          # electron, microns (constant here)
    phi_e = 0.0         # at phi = phi_e the E_phi of +m and -m cancel
    units = "SI"

    label_field = label_files + '_Robs%inm_xe%inm_z%.1fum' % (R*1e3, x_e*1e3, z)
    info = ('R = %.3f um, phi = %.2f, z = %.2f um, x_e = %.3f um, phi_e = %.2f, beta = %.2f, a = %.3f um'
            % (R, phi, z, x_e, phi_e, beta, a_cyl))

    print('Self-test of the tau-integration of the PPA pole terms: max rel. diff = %.1e'
          % check_PPA_tau_integration(beta=beta))

    # -----------------------------
    # A) straight trajectory, infinite window: exact electron line vs PPA
    # -----------------------------
    print('A) straight trajectory: electron line (Fresnel files) and PPA')
    energy_list = np.linspace(0.3, 3.4, 3001)
    dlog = np.logspace(-7, -1.7, 60)          # to resolve the micro-eV wide resonances
    for m in list_m:
        rpp_of_E, rsp_of_E, poles = fresnel_coeff_of_E(m)
        branches = load_PPA_file(m)
        Egrid = np.unique(np.concatenate([energy_list] +
                                         [p[0].real + np.concatenate([-dlog, [0.0], dlog]) for p in poles]))
        Egrid = Egrid[(Egrid >= energy_list[0]) & (Egrid <= energy_list[-1])]

        _, ER, Ephi, EZ = Eind_electron_line_spectrum_medium2_m(Egrid, beta, R, phi, z, x_e, phi_e,
                                                               m, rpp_of_E, rsp_of_E, units)
        _, ER_p, Ephi_p, EZ_p = Eind_PPA_electron_line_spectrum_medium2_m(Egrid, beta, R, phi, z, x_e, phi_e,
                                                                         m, branches, units)
        print('  m = +-%i : poles at E =' % m, ', '.join('%.5f' % p[0].real for p in poles), 'eV')

        header = ('energy (eV)     Re(E_R)     Im(E_R)     Re(E_phi)     Im(E_phi)     Re(E_z)     Im(E_z)   [exact]'
                  '     Re(E_R)     Im(E_R)     Re(E_phi)     Im(E_phi)     Re(E_z)     Im(E_z)   [PPA]\n'
                  'induced field of the orders +-%i times pi*beta*conv (%s), straight trajectory, ' % (m, units) + info)
        np.savetxt('Eind_electron_line_m%i' % m + label_field + '.txt',
                   np.column_stack([Egrid, ER.real, ER.imag, Ephi.real, Ephi.imag, EZ.real, EZ.imag,
                                    ER_p.real, ER_p.imag, Ephi_p.real, Ephi_p.imag, EZ_p.real, EZ_p.imag]),
                   fmt='%1.11e', delimiter='\t', header=header)

        plt.figure(figsize=tamfig)
        plt.title(r'$m = \pm %i$, straight trajectory, $x_e$ = %i nm, $R$ = %i nm' % (m, x_e*1e3, R*1e3),
                  fontsize=tamtitle)
        plt.semilogy(Egrid, np.abs(EZ), '-', color='C3', lw=1.2, label=r'$|E_z|$')
        plt.semilogy(Egrid, np.abs(ER), '-', color='C0', lw=1.2, label=r'$|E_R|$')
        plt.semilogy(Egrid, np.abs(EZ_p), '--', color='k', lw=0.7, label='PPA')
        plt.semilogy(Egrid, np.abs(ER_p), '--', color='k', lw=0.7)
        plt.xlabel(r'$\hbar\omega$ (eV)', fontsize=tamletra, labelpad=labelpadx)
        plt.ylabel(r'$|E^{\rm ind}(\omega)|$ (V s/m)', fontsize=tamletra, labelpad=labelpady)
        plt.tick_params(labelsize=tamnum, length=2, width=1, direction="in", which='both', pad=pad)
        plt.legend(loc='best', fontsize=tamlegend - 2, frameon=0, handlelength=1.2, labelspacing=0.1)
        plt.savefig('Eind_electron_line_m%i' % m + label_field + '.png', format='png',
                    bbox_inches='tight', pad_inches=0.09, dpi=dpi)
        plt.close()

    # -----------------------------
    # B) PPA with a finite window [-T, T] (your tau-integration), first crossing of m = 1
    # -----------------------------
    print('B) PPA with the window [-T, T] around the first crossing of m = 1')
    m = 1
    T = 500e-15             # seconds (T > z/v)
    Ntau = 12000
    rpp_of_E, rsp_of_E, poles = fresnel_coeff_of_E(m)
    branches = load_PPA_file(m)
    E_star = min(p[0].real for p in poles)
    energy_win = np.linspace(E_star - 0.04, E_star + 0.04, 321)

    x_e_tau_left = x_e      # or arrays / a callable x_e(tau) for a general trajectory
    x_e_tau_right = x_e
    _, ER_T, Ephi_T, EZ_T = Eind_PPA_spectrum_vectorized_medium2_m(energy_win, beta, R, phi, z, phi_e,
                                                                  x_e_tau_left, x_e_tau_right, T, Ntau,
                                                                  m, branches, units)
    _, ER_i, Ephi_i, EZ_i = Eind_PPA_electron_line_spectrum_medium2_m(energy_win, beta, R, phi, z, x_e, phi_e,
                                                                     m, branches, units)
    _, ER_x, Ephi_x, EZ_x = Eind_electron_line_spectrum_medium2_m(energy_win, beta, R, phi, z, x_e, phi_e,
                                                                 m, rpp_of_E, rsp_of_E, units)

    header = ('energy (eV)     Re(E_R)     Im(E_R)     Re(E_phi)     Im(E_phi)     Re(E_z)     Im(E_z)\n'
              'PPA induced field of the orders +-%i times pi*beta*conv (%s), window [-T, T], T = %.0f fs, '
              'Ntau = %i, x_e constant, ' % (m, units, T*1e15, Ntau) + info)
    np.savetxt('Eind_PPA_window_m%i' % m + label_field + '_T%ifs.txt' % (T*1e15),
               np.column_stack([energy_win, ER_T.real, ER_T.imag, Ephi_T.real, Ephi_T.imag, EZ_T.real, EZ_T.imag]),
               fmt='%1.11e', delimiter='\t', header=header)

    plt.figure(figsize=tamfig)
    plt.title(r'$m = \pm 1$, $x_e$ = %i nm, $R$ = %i nm, $z$ = %.1f $\mu$m' % (x_e*1e3, R*1e3, z), fontsize=tamtitle)
    plt.semilogy(energy_win, np.abs(EZ_T), '-', color='C3', lw=1.2, label=r'PPA, $T$ = %i fs' % (T*1e15))
    plt.semilogy(energy_win, np.abs(EZ_i), '--', color='k', lw=0.8, label=r'PPA, $T\to\infty$')
    plt.semilogy(energy_win, np.abs(EZ_x), ':', color='C0', lw=1.2, label=r'exact, $T\to\infty$')
    plt.xlabel(r'$\hbar\omega$ (eV)', fontsize=tamletra, labelpad=labelpadx)
    plt.ylabel(r'$|E^{\rm ind}_z(\omega)|$ (V s/m)', fontsize=tamletra, labelpad=labelpady)
    plt.tick_params(labelsize=tamnum, length=2, width=1, direction="in", which='both', pad=pad)
    plt.legend(loc='best', fontsize=tamlegend - 2, frameon=0, handlelength=1.2, labelspacing=0.1)
    plt.savefig('Eind_PPA_window_m%i' % m + label_field + '_T%ifs.png' % (T*1e15), format='png',
                bbox_inches='tight', pad_inches=0.09, dpi=dpi)
    plt.close()
