#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. S2 pipeline (copy of plot_E_spectrum_PPA_vs_full_dielectric_m.py; only the input and
output paths were changed).  Run from anywhere:  python simulations/higher_orders/spectra_m_orders.py
Outputs go to simulations/output/higher_orders/; the m = 0..3 spectra in the window of
m = 0 ("full numerics", *_window_m0_* files) are the tables data/FigS2_m*.txt.

Frequency domain only: induced field E(omega) outside the dielectric cylinder (medium 2)
for the azimuthal orders m = 0, 1, 2, 3, with the bent trajectory x_e(t) of
plot_E_temporal_field_with_PPA_dielectric_dimensionless.py (same V0, theta, b, R, z and
tau grids).  PPA vs full numerics, around the phase-matching energy of each m.

  PPA           : Eind_PPA_spectrum_vectorized_medium2_m (+-qp poles of every branch; order +m, or +-m if sum_pm_m)
  full numerics : PPA pole terms + exact non-pole remainder (radiation continuum and near
                  field) from the exact 4x4 Fresnel coefficients (Eq. S21), see
                  Eind_full_spectrum_vectorized_medium2_m.  The remainder is smooth in q, so
                  it lives within ~(x_e - a) + (R - a) of the passage time z/v and its
                  tau-integral only samples x_e(z/v); check_bruteforce = True verifies it
                  against the brute-force q- and tau-integral at a few energies.
  poles         : PPA_poles_residues_m<m><label>.txt, recomputed exactly on the energy window
                  (load_PPA_window), since at the crossing the resonance is ~1e5 x background.
The total field is the sum over m; E_phi vanishes for phi = phi_e.
"""
import os
pwd = os.path.dirname(os.path.abspath(__file__))
os.chdir(pwd)

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit

from E_temporal_field_with_PPA_medium2_m import Eind_PPA_spectrum_vectorized_medium2_m
from E_temporal_field_with_PPA_medium2_m import Eind_remainder_spectrum_medium2_m, Eind_remainder_bruteforce_medium2_m
from electric_field_PPA_aux_m import load_PPA_file, load_PPA_window, crossing_energies, a_cyl, epsi1_files

#%%

from global_constants import constants
hb, c, alpha, me_c2_eV, mu1, mu2 = constants()
aux = hb*c

path_plots = os.path.join(pwd, '..', 'output', 'higher_orders')
path_trajectory_electron = os.path.join(pwd, '..', '..', 'data', 'inputs')
os.makedirs(path_plots, exist_ok=True)

tamfig = [3.5, 3]
tamfig2 = [4.1, 3]
tamletra = 13
tamtitle = 10
tamnum = tamletra
tamlegend = tamletra
labelpady = 3
labelpadx = 2
pad = 2.5
lw = 2
dpi = 500

calculate_fields = True    # False: import the saved spectra
check_bruteforce = False   # True: brute-force check of the full numerics (slow, ~3 min per energy for 6 um)
bruteforce_s_cut = [3.0, 6.0]          # microns: the brute force converges to the fast value as ~1/s_cut
bruteforce_energies = [0.0, 0.005]     # eV, offsets from E0

list_m = [0, 1, 2, 3]
# False (Fig. S2 of the SM, 18 Dec 2026): each m > 0 curve is the order +m alone; the -m order has the
# same intensity (mirror symmetry about the electron plane, E_phi changes sign).  True: coherent sum
# of +m and -m (2.85-4.0 x |E_+m|^2 near omega_WG).
sum_pm_m = False
crossing_index = {0: 0, 1: 0, 2: 0, 3: 0}   # which crossing of each m (0 = lowest energy)

medium = 2
R_nano = 200
R_microns = R_nano*1e-3
a = R_microns ## radius in microns, the coordinates are in microns
a_nm = a*1e3

# x_norm_a = 0.001        #on the surface, so close as possible
z = 2  # after interaction

bmin_norm_a_input = 0.1      # turning point b/a (20 nm)
xmin_norm_a_input = bmin_norm_a_input + 1
beta = 0.7

im_epsi1 = 1*1e-5
re_epsi1 = 12.25
epsi1 = re_epsi1 + 1j*im_epsi1
if abs(epsi1 - epsi1_files) > 1e-12 or abs(a - a_cyl) > 1e-12:
    raise ValueError("the PPA files are for a = %.3f um, epsi1 = %s: regenerate them" % (a_cyl, epsi1_files))

if im_epsi1 == 1*1e-3:
    deltaE = 0.05   # eV
    deltaEplot = deltaE*1.1
elif im_epsi1 == 1*1e-4:
    deltaE = 0.03   # eV
    if R_nano == 200:
        deltaE = 0.01   # eV
    deltaEplot = deltaE*0.4
elif im_epsi1 == 1*1e-5:
    deltaE = 0.02   # eV
    if R_nano == 200:
        deltaE = 0.01   # eV
    deltaEplot = deltaE*0.2

ngrid = 500          # energies per m
phi = 0.0            # observation point and electron in the same azimuthal plane
phi_e = 0.0

TM_info = '_Re_epsi1_%.2f_Im_epsi1_%.5f' % (re_epsi1, im_epsi1)

labelEsq_w_norm = r"$|\mathbf{E}^{\text{ind}}|^2$ $\times$ ($a\omega_{\text{WG}})^2$ (V$^2$)"
labelE_w = r"$|E^{\rm ind}_{j}|$ (V$\cdot$s/m)"

#%%

def beta_to_keV(beta, m0c2_keV=me_c2_eV*1e-3):
    beta = np.asarray(beta, dtype=float)
    if np.any((beta < 0) | (beta >= 1)):
        raise ValueError("beta must satisfy 0 <= beta < 1")
    gamma = 1.0 / np.sqrt(1.0 - beta**2)
    return (gamma - 1.0) * m0c2_keV

Ee_electron_keV = beta_to_keV(beta)

y0_norm_a = 0
eta = 1 ## d/a has to be bigger than 1, and not exactly 1
label_Ee = '_Ee%ikeV' % (Ee_electron_keV)
label_txt = '_ymin_norm_a%i_a%inm_eta%.2f_beta%.3f' % (y0_norm_a, a_nm, eta, beta) ## all normalize to width w

# V0 and theta of the Fig. 1 trajectory, computed as in figures/Fig1.py (src/trajectory.fig1_angle);
# run figures/Fig1.py --recompute and copy its trajectory to data/inputs/ first.
import sys
sys.path.insert(0, os.path.abspath(os.path.join(pwd, '..', '..', 'src')))
from trajectory import fig1_angle, load_potential_profile
_, _, _V_interp = load_potential_profile(os.path.join(path_trajectory_electron, 'potential_profile.txt'))
theta_mrad_val, V0_val = fig1_angle(beta, bmin_norm_a_input, _V_interp, a_nm, 0.2/beta**2)   # V0 = 0.2 V/beta^2
print("Fig. 1 trajectory: b/a = %.2f, theta = %.10f mrad, V0 = %.10f V" % (bmin_norm_a_input, theta_mrad_val, V0_val))
theta_val = theta_mrad_val * 1e-3

#2) import xe(t) for a fixed solution of (V0, theta) of the turning point of the electron
os.chdir(path_trajectory_electron)
name_file = 'trajectory_Fig1_beta0.700_theta%.3fmrad.txt' % theta_mrad_val
table_trajectory = np.loadtxt(name_file, delimiter=" ", skiprows=1, encoding=None)
[t_full, x_full] = np.transpose(table_trajectory)
## x/a as a function of t (seconds), x measured from the center of the cylinder
x_norm_a_t = interp1d(t_full, x_full, kind="linear", bounds_error=True)
os.chdir(pwd)

def x_e_of_tau(tau):
    """electron radial position in microns"""
    return np.array(x_norm_a_t(tau))*a

#%%

if medium == 2:
    # R = a * (1 + x_norm_a)
    # print("outside cylinder:", R > a)
    R = a

v = c*beta
# tau window: converged as in figures/Fig1.py (ppa_field.converged_tau_window, step 0.6 fs).
# Earlier Fig. S2: T = 3500 fs, Ntau = 15000.
from ppa_field import converged_tau_window, ntau_for_window
# The lowest phase-matching energy of the orders computed sets the window (the coupling decays as
# K_m(Delta x_e) with Delta ~ omega, and the K_0 ratio used there decays slowest of all m):
# 0.627 eV (m = 1) at v/c = 0.7, against 1.082 eV for m = 0.
E0_window = min(crossing_energies(load_PPA_file(m), beta)[crossing_index[m]][0] for m in list_m)
T = converged_tau_window(t_full, x_full, a, beta, E0_window)
Ntau = ntau_for_window(T)
t_cut = z/(beta*c) ## z in um and c in um/s
if abs(t_cut) > T:
    raise ValueError(f"Need T >= |z/(beta*c)| = {abs(t_cut):.3e}. Got T={T:.3e}")
x_e_star = float(x_e_of_tau(t_cut))       # electron position when it crosses the plane z
print("T = %.0f fs, Ntau = %i, x_e(z/v)/a = %.4f" % (T*1e15, Ntau, x_e_star/a))

header_common = (
    "# Induced electric field E(omega) of the order(s) %s, medium 2 (outside)\n" % ("+-m" if sum_pm_m else "+m") +
    "# Geometry: dielectric cylinder, epsilon1 = %s\n" % epsi1 +
    f"# Cylinder radius a = {a:.6e} micron ({a_nm:.1f} nm)\n"
    f"# Observation point: R = {R:.6e} micron, phi = {phi:.3f}, z = {z:.6e} micron\n"
    f"# Electron velocity beta = {beta:.4f}, phi_e = {phi_e:.3f}\n"
    f"# Impact parameter (normalized): b/a = {bmin_norm_a_input:.3f}\n"
    f"# voltage V0 = {V0_val} V and theta = {theta_mrad_val} mrad\n"
    f"# tau window T = {T*1e15:.1f} fs, Ntau = {Ntau}\n"
    "# Units: energy in eV, E in SI units (V*s/m)\n"
)

#%%

def lorentzian(E, A, E0, w):
    return A / (1.0 + ((E - E0)/w)**2)

def fit_width(E, y, E0):
    """Lorentzian with the height fixed at max(y) and the centre at E0: half width w (eV)"""
    A_fixed = np.max(y)
    mask = y > A_fixed/2
    w_init = max(0.5*(E[mask].max() - E[mask].min()), 1e-6) if np.any(mask) else 1e-4
    w_fit, _ = curve_fit(lambda E, w: lorentzian(E, A_fixed, E0, w), E, y, p0=[w_init],
                         bounds=([1e-7], [0.02]), maxfev=50000)
    return A_fixed, float(w_fit[0])

#%%

print("Compute the spectra (PPA and full numerics) for m =", list_m)

results = {}
for m in list_m:
    crossings = crossing_energies(load_PPA_file(m), beta)
    E0, ib0 = crossings[crossing_index[m]]
    energy_list = np.linspace(E0 - deltaE, E0 + deltaE, ngrid)
    label_m = '_m%i_E0%.5feV' % (m, E0)

    filename_PPA = (f"E_spectrum_PPA_beta{beta:.2f}_a{int(a_nm)}nm_R{R*1e3:.2f}nm_z{z:.2f}um_Ntau{Ntau}"
                    f"_medium{medium}" + label_m + TM_info + ".txt")
    filename_full = (f"E_spectrum_beta{beta:.2f}_a{int(a_nm)}nm_R{R*1e3:.2f}nm_z{z:.2f}um_Ntau{Ntau}"
                     f"_medium{medium}" + label_m + TM_info + ".txt")
    columns = ("# Columns:\n# 1: energy (eV)\n# 2,3: Re, Im E_R(w) (V*s/m)\n"
               "# 4,5: Re, Im E_phi(w) (V*s/m)\n# 6,7: Re, Im E_z(w) (V*s/m)\n")

    if calculate_fields:
        print("  m = %i: crossing of branch %i at E0 = %.5f eV" % (m, ib0, E0))
        # poles and residues recomputed exactly on the window
        branches = load_PPA_window(m, energy_list[0] - 1e-4, energy_list[-1] + 1e-4)

        # PPA: tau-integration of the pole terms with the bent trajectory
        energy_list_eV, ER, Ephi, Ez = Eind_PPA_spectrum_vectorized_medium2_m(
            energy_list, beta, R, phi, z, phi_e, x_e_of_tau, x_e_of_tau, T, Ntau, m, branches, units="SI", sum_pm_m=sum_pm_m)

        # full numerics = pole terms + exact non-pole remainder
        _, rR, rPhi, rZ = Eind_remainder_spectrum_medium2_m(
            energy_list, beta, R, phi, z, x_e_star, phi_e, m, branches, units="SI", sum_pm_m=sum_pm_m)
        ER_num, Ephi_num, Ez_num = ER + rR, Ephi + rPhi, Ez + rZ

        for fname, (eR, ePhi, eZ), what in [(filename_PPA, (ER, Ephi, Ez), "PPA"),
                                            (filename_full, (ER_num, Ephi_num, Ez_num), "full numerics")]:
            np.savetxt(os.path.join(path_plots, fname),
                       np.column_stack((energy_list_eV, eR.real, eR.imag, ePhi.real, ePhi.imag, eZ.real, eZ.imag)),
                       header=header_common + "# %s, m = +-%i, crossing of branch %i at E0 = %.6f eV\n" % (what, m, ib0, E0)
                       + columns, comments="")

        if check_bruteforce:
            # brute-force q- and tau-integral of the non-pole remainder with the actual trajectory
            # (exact r(q) at every tau with |z - v tau| < s_cut) vs the fast value used above
            for E_chk in E0 + np.array(bruteforce_energies):
                _, lR, lPhi, lZ = Eind_remainder_spectrum_medium2_m(np.array([E_chk]), beta, R, phi, z, x_e_star,
                                                                    phi_e, m, branches, units="SI", sum_pm_m=sum_pm_m)
                for s_cut in bruteforce_s_cut:
                    bf = Eind_remainder_bruteforce_medium2_m(E_chk, beta, R, phi, z, phi_e, x_e_of_tau, m, branches,
                                                             s_cut=s_cut)
                    print("    check E = %.5f eV, s_cut = %.0f um: remainder brute force / fast: E_z %.4f%+.4fj, E_R %.4f%+.4fj"
                          % (E_chk, s_cut, (bf[2]/lZ[0]).real, (bf[2]/lZ[0]).imag, (bf[0]/lR[0]).real, (bf[0]/lR[0]).imag))
    else:
        tab = np.loadtxt(os.path.join(path_plots, filename_PPA), comments="#")
        energy_list_eV, ER, Ephi, Ez = tab[:, 0], tab[:, 1] + 1j*tab[:, 2], tab[:, 3] + 1j*tab[:, 4], tab[:, 5] + 1j*tab[:, 6]
        tab = np.loadtxt(os.path.join(path_plots, filename_full), comments="#")
        ER_num, Ephi_num, Ez_num = tab[:, 1] + 1j*tab[:, 2], tab[:, 3] + 1j*tab[:, 4], tab[:, 5] + 1j*tab[:, 6]

    results[m] = dict(E0=E0, ib0=ib0, E=energy_list_eV, PPA=(ER, Ephi, Ez), full=(ER_num, Ephi_num, Ez_num))

#%%

print("Plot the spectra and fit with lorentzian")

a_m = a * 1e-6              # a is in microns, convert to meters
for m in list_m:
    r = results[m]
    E0 = r['E0']
    omega_WG = E0 / hb
    cte_Esq_w = (a_m*omega_WG)**2
    E_norm = r['E']/E0
    labelpng = '_beta%.2f_Ntau%i_medium%i_m%i' % (beta, Ntau, medium, m)
    title = r'$m = %s$, $\hbar\omega_{\rm WG}$ = %.4f eV' % ('0' if m == 0 else r'\pm%i' % m, E0)

    Esq_PPA = sum(np.abs(Ej)**2 for Ej in r['PPA'])*cte_Esq_w          # V^2
    Esq_full = sum(np.abs(Ej)**2 for Ej in r['full'])*cte_Esq_w
    A_PPA, w_PPA = fit_width(r['E'], Esq_PPA, E0)
    A_full, w_full = fit_width(r['E'], Esq_full, E0)
    r.update(Esq_PPA=Esq_PPA, Esq_full=Esq_full, w_PPA=w_PPA, w_full=w_full)
    print("  m = %i: Gamma_fit = %.4f meV (PPA), %.4f meV (full); peak |E|^2 full/PPA = %.6f"
          % (m, 2*w_PPA*1e3, 2*w_full*1e3, A_full/A_PPA))

    # --- Plot 1: total field intensity |E|^2, PPA vs full numerics ---
    plt.figure(figsize=tamfig2)
    # plt.title(title, fontsize=tamtitle)
    plt.plot(E_norm, Esq_PPA, lw=lw, color="blue", label="PPA")
    plt.plot(E_norm, Esq_full, "--", lw=lw, color="red", label="full numerics")
    plt.plot(E_norm, lorentzian(r['E'], A_PPA, E0, w_PPA), ":", lw=1, color="black", label="Lorentzian fit")
    plt.xlabel(r"Photon frequency $\omega/\omega_{\text{WG}}$", fontsize=tamletra)
    plt.ylabel(labelEsq_w_norm, fontsize=tamletra)
    plt.tick_params(labelsize=tamnum, direction="in", which='both', pad=pad)
    plt.legend(loc='best', markerscale=0.7, fontsize=tamlegend - 3, frameon=0, labelspacing=0.3,
               handletextpad=0.2, handlelength=1.2)
    plt.xlim([1 - deltaEplot/E0, 1 + deltaEplot/E0])
    plt.savefig(os.path.join(path_plots, 'Esqr_norm_vs_energy_PPA_vs_full' + labelpng + '.png'), format='png',
                bbox_inches='tight', pad_inches=0.03, dpi=dpi)
    # plt.close()

    # --- Plot 2: components on the whole window (log), PPA vs full numerics ---
    plt.figure(figsize=tamfig2)
    # plt.title(title, fontsize=tamtitle)
    for Ej_P, Ej_F, col, name in [(r['PPA'][2], r['full'][2], 'C3', 'z'), (r['PPA'][0], r['full'][0], 'C0', 'R')]:
        plt.semilogy(E_norm, np.abs(Ej_P), '-', color=col, lw=1.5, label=r'$|E_%s|$ PPA' % name)
        plt.semilogy(E_norm, np.abs(Ej_F), '--', color='k', lw=0.9, label=r'$|E_%s|$ full' % name)
    plt.xlabel(r"Photon frequency $\omega/\omega_{\text{WG}}$", fontsize=tamletra)
    plt.ylabel(labelE_w, fontsize=tamletra)
    plt.tick_params(labelsize=tamnum, direction="in", which='both', pad=pad)
    plt.legend(loc='best', fontsize=tamlegend - 4, frameon=0, labelspacing=0.2, handlelength=1.2)
    plt.savefig(os.path.join(path_plots, 'E_components_vs_energy_PPA_vs_full' + labelpng + '.png'), format='png',
                bbox_inches='tight', pad_inches=0.03, dpi=dpi)
    # plt.close()

#%%

# --- summary: |E|^2 of every m, PPA vs full numerics ---
fig, axs = plt.subplots(2, 2, figsize=[8.2, 6.2])
for ax, m in zip(axs.flat, list_m):
    r = results[m]
    E_norm = r['E']/r['E0']
    ax.plot(E_norm, r['Esq_PPA'], lw=lw, color="blue", label="PPA")
    ax.plot(E_norm, r['Esq_full'], "--", lw=lw, color="red", label="full numerics")
    ax.set_xlim([1 - deltaEplot/r['E0'], 1 + deltaEplot/r['E0']])
    ax.set_title(r'$m = %s$, $\hbar\omega_{\rm WG}$ = %.4f eV, $\Gamma_f$ = %.3f meV'
                 % ('0' if m == 0 else r'\pm%i' % m, r['E0'], 2*r['w_full']*1e3), fontsize=tamtitle)
    ax.set_xlabel(r"$\omega/\omega_{\text{WG}}$", fontsize=tamletra - 2)
    ax.set_ylabel(labelEsq_w_norm, fontsize=tamletra - 3)
    ax.tick_params(labelsize=tamnum - 3, direction="in", which='both', pad=pad)
    ax.legend(loc='best', fontsize=tamlegend - 4, frameon=0)
plt.tight_layout()
plt.savefig(os.path.join(path_plots, 'Esqr_norm_vs_energy_PPA_vs_full_all_m_beta%.2f_Ntau%i_medium%i.png'
                         % (beta, Ntau, medium)), format='png', bbox_inches='tight', pad_inches=0.03, dpi=dpi)
# plt.close()

#%%
# --- all the orders in the energy window of m = 0, normalized with omega_WG of m = 0 ---
# (full numerics; below its cutoffs an order has no guided pole and only the non-pole part)
m_ref = 0
if m_ref in results:
    print("All the orders in the window of m = %i" % m_ref)
    r_ref = results[m_ref]
    E0_ref = r_ref['E0']
    energy_ref = r_ref['E']
    cte_Esq_ref = (a_m*E0_ref/hb)**2           # (a omega_WG)^2 with omega_WG of m = m_ref
    overlap = {m_ref: r_ref['full']}
    for m in list_m:
        if m == m_ref:
            continue
        label_w = '_m%i_window_m%i_E0%.5feV' % (m, m_ref, E0_ref)
        filename_w_PPA = (f"E_spectrum_PPA_beta{beta:.2f}_a{int(a_nm)}nm_R{R*1e3:.2f}nm_z{z:.2f}um_Ntau{Ntau}"
                          f"_medium{medium}" + label_w + TM_info + ".txt")
        filename_w = (f"E_spectrum_beta{beta:.2f}_a{int(a_nm)}nm_R{R*1e3:.2f}nm_z{z:.2f}um_Ntau{Ntau}"
                      f"_medium{medium}" + label_w + TM_info + ".txt")
        if calculate_fields:
            branches = load_PPA_window(m, energy_ref[0] - 1e-4, energy_ref[-1] + 1e-4)   # [] below the cutoffs
            print("  m = %i: guided branches in the window:" % m, [br['branch'] for br in branches])
            _, pR, pPhi, pZ = Eind_PPA_spectrum_vectorized_medium2_m(
                energy_ref, beta, R, phi, z, phi_e, x_e_of_tau, x_e_of_tau, T, Ntau, m, branches, units="SI", sum_pm_m=sum_pm_m)
            _, rR, rPhi, rZ = Eind_remainder_spectrum_medium2_m(
                energy_ref, beta, R, phi, z, x_e_star, phi_e, m, branches, units="SI", sum_pm_m=sum_pm_m)
            for fname, (eR, ePhi, eZ), what in [(filename_w_PPA, (pR, pPhi, pZ), "PPA"),
                                                (filename_w, (pR + rR, pPhi + rPhi, pZ + rZ), "full numerics")]:
                np.savetxt(os.path.join(path_plots, fname),
                           np.column_stack((energy_ref, eR.real, eR.imag, ePhi.real, ePhi.imag, eZ.real, eZ.imag)),
                           header=header_common + "# %s, m = %s%i, in the window of m = %i (E0 = %.6f eV)\n"
                           % (what, "+-" if sum_pm_m else "+", m, m_ref, E0_ref) + columns, comments="")
            overlap[m] = (pR + rR, pPhi + rPhi, pZ + rZ)
        else:
            tab = np.loadtxt(os.path.join(path_plots, filename_w), comments="#")
            overlap[m] = (tab[:, 1] + 1j*tab[:, 2], tab[:, 3] + 1j*tab[:, 4], tab[:, 5] + 1j*tab[:, 6])

    Esq_m = {m: sum(np.abs(Ej)**2 for Ej in overlap[m])*cte_Esq_ref for m in list_m}      # V^2
    E_tot = [sum(overlap[m][j] for m in list_m) for j in range(3)]                       # coherent sum of the orders
    Esq_tot = sum(np.abs(Ej)**2 for Ej in E_tot)*cte_Esq_ref
    E_norm_ref = energy_ref/E0_ref
    in_plot = np.abs(energy_ref - E0_ref) <= deltaEplot
    i_pk = int(np.argmin(np.abs(energy_ref - E0_ref)))
    # the orders add coherently at the observation point (phi = phi_e): interference counts, not |E_m|^2
    ranges = [("peak", np.arange(len(energy_ref)) == i_pk), ("|dE| < Gamma", None),
              ("plotted range", in_plot), ("whole window", np.ones(len(energy_ref), bool))]
    A_ref, w_ref = fit_width(energy_ref, Esq_m[m_ref], E0_ref)
    ranges[1] = ("|dE| < Gamma", np.abs(energy_ref - E0_ref) <= 2*w_ref)
    print("  (ranges: " + ", ".join(name for name, _ in ranges) + ")")
    for m in list_m:
        if m == m_ref:
            continue
        ratio = Esq_m[m]/Esq_m[m_ref]
        both = sum(np.abs(overlap[m_ref][j] + overlap[m][j])**2 for j in range(3))*cte_Esq_ref
        chg = np.abs(both/Esq_m[m_ref] - 1)
        print("  m = %i: max |E_m|^2/|E_%i|^2 = " % (m, m_ref) + ", ".join("%.1e" % ratio[s].max() for _, s in ranges)
              + " ; max change of |E|^2 when added coherently = " + ", ".join("%.1e" % chg[s].max() for _, s in ranges))
    chg = np.abs(Esq_tot/Esq_m[m_ref] - 1)
    print("  sum of the orders: max change of |E|^2 = " + ", ".join("%.1e" % chg[s].max() for _, s in ranges))
    A_tot, w_tot = fit_width(energy_ref, Esq_tot, E0_ref)
    print("  Gamma_fit = %.4f meV (m = %i alone), %.4f meV (sum of the orders)" % (2*w_ref*1e3, m_ref, 2*w_tot*1e3))

    colors_m = {0: 'blue', 1: 'C1', 2: 'C2', 3: 'C3'}
    cmap_m = plt.cm.plasma          # sequential: dark (m = 0) -> light (largest m); or viridis, cividis
    colors_m = {m: cmap_m(0.8*i/max(len(list_m) - 1, 1)) for i, m in enumerate(sorted(list_m))}
    label_order = lambda m: r'$m = 0$' if m == 0 else r'$m = %i$' % m
    labelpng_w = '_window_m%i_beta%.2f_Ntau%i_medium%i' % (m_ref, beta, Ntau, medium)
    for yscale, xlim, tag in [("linear", deltaEplot, ""), ("log", deltaE, "_log")]:
        plt.figure(figsize=tamfig2)
        # plt.title(r'$\hbar\omega_{\rm WG}$ = %.4f eV ($m = %i$)' % (E0_ref, m_ref), fontsize=tamtitle)
        for m in list_m:
            plt.plot(E_norm_ref, Esq_m[m], '-.' if m == 3 else '-', lw=lw if m != 3 else 1.5,
                     color=colors_m.get(m, 'k'), label=label_order(m))
        # plt.plot(E_norm_ref, Esq_tot, '--', lw=1.2, color='k', label=r'sum')
        plt.yscale(yscale)
        plt.xlabel(r"Photon frequency $\omega/\omega_{\text{WG}}$", fontsize=tamletra)
        plt.ylabel(labelEsq_w_norm, fontsize=tamletra)
        plt.tick_params(labelsize=tamnum, direction="in", which='both', pad=pad)
        if yscale == "linear":
            plt.legend(loc='best', markerscale=0.7, fontsize=tamlegend,frameon=0,labelspacing =0.3,
                   handletextpad=0.2, handlelength=0.7)
        plt.xlim([1 - xlim/E0_ref, 1 + xlim/E0_ref])
        plt.savefig(os.path.join(path_plots, 'Esqr_norm_vs_energy_all_m' + labelpng_w + tag + '.png'), format='png',
                    bbox_inches='tight', pad_inches=0.03, dpi=dpi)
        
        plt.savefig(os.path.join(path_plots, 'Esqr_norm_vs_energy_all_m' + labelpng_w + tag + '.pdf'), format='pdf',
                    bbox_inches='tight', pad_inches=0.03, dpi=dpi)
        # plt.close()

    # --- Change in intensity when all included orders are added coherently ---
    # chg was calculated above from Esq_tot = |sum_m E_m|^2, not sum_m |E_m|^2.
    # The intensity normalization cancels in this dimensionless quantity.
    plt.figure(figsize=tamfig2)
    plt.plot(E_norm_ref, np.where(chg > 0, chg, np.nan), color='k', lw=lw)
    plt.yscale('log')
    plt.xlim([1 - deltaEplot/E0_ref, 1 + deltaEplot/E0_ref])
    plt.xlabel(r"Photon frequency $\omega/\omega_{\mathrm{WG}}$", fontsize=tamletra)
    plt.ylabel(r"$\left||\mathbf{E}_{\rm tot}|^2/|\mathbf{E}_{0}|^2-1\right|$", fontsize=tamletra)
    plt.tick_params(labelsize=tamnum, direction='in', which='both', pad=pad)
    for ext in ('png', 'pdf'):
        plt.savefig(os.path.join(path_plots, 'Coherent_total_change' + labelpng_w + '.' + ext),
                    format=ext, bbox_inches='tight', pad_inches=0.03,
                    **({'dpi': dpi} if ext == 'png' else {}))
