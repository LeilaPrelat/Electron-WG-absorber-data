#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on 2026

Hybrid modes (m >= 1) of a dielectric cylinder as a function of (energy, q*R),
with q the wavenumber along the axis and R the radius of the cylinder.

Same logic as TM_dielectric_modes_vs_energy_qR_clipped_normalized.py, but using
the full 4x4 boundary-condition matrix M_qm of Eq. (S21b),

        [ A_qmsp ]
        [ r_qmsp ]  =  M_qm^{-1} . S_qmp ,          (S21a)
        [ A_qmpp ]
        [ r_qmpp ]

with the source S_qmp of Eq. (S21c).  The dispersion relation of the order-m
(hybrid) guided modes is det(M_qm) = 0, which is found here by MINIMIZING
|det M_qm| over the energy at each fixed q*R inside the guided band
omega/c < q < sqrt(eps1) omega/c.

The Fresnel coefficients (A_qmsp, r_qmsp, A_qmpp, r_qmpp) are obtained by
solving the linear system M_qm . x = S_qmp; they are evaluated along the
electron line q = omega/v (v = beta*c), where they are needed for the
electron-coupling problem, and their poles coincide with the crossings of the
electron line with the dispersion branches.

epsilon_2 is host medium = 1 (vacuum)
epsilon_1 is inside the cylinder (dielectric)

Outputs (per azimuthal order m):
  - hybrid_modes_m<m>_energy_qa<label>.txt : dispersion, columns
        branch  Re(q*R)  energy(eV)  |det M~|
  - fresnel_coeff_m<m>_electron_line<label>.txt : Fresnel coefficients, columns
        energy(eV) q*R Re/Im(A_sp) Re/Im(r_sp) Re/Im(A_pp) Re/Im(r_pp) |r_sp| |r_pp|
  - modes_norm_m<m><label>.png : color map of |det M~| with the solutions on top
  - fresnel_coeff_m<m><label>.png : |r_sp|, |r_pp| along the electron line
  - dispersion_relation_all_m<label>.png : all branches, normalized units
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.ticker as ticker
from scipy.optimize import minimize_scalar, brentq
from scipy.interpolate import PchipInterpolator
from scipy import special
import os

pwd = os.path.dirname(os.path.abspath(__file__))

# %%

# constants (same values as global_constants.constants())
hb = 6.582119569e-16          # hbar in eV*s
c = 2.99792458e14             # speed of light in microns/s
aux = hb * c                  # = 0.19732698 eV*micron
mu1, mu2 = 1, 1
epsi2 = 1

# %%

print("Defining the parameters: radius of cylinder and velocity of electron")

beta = 0.7                    # electron velocity (units of c)
R_nano = 200
R_microns = R_nano * 1e-3

im_epsi1 = 1 * 1e-5
re_epsi1 = 12.25
epsi1 = re_epsi1 + 1j * im_epsi1

list_m = [1, 2, 3]            # azimuthal orders to solve (m = 0 handled by the TM/TE script)

label_info = '_Re_epsi1_%.2f_Im_epsi1_%.1e_R%inm_beta%.2f' % (re_epsi1, im_epsi1, R_nano, beta)

# %%

delta = 1e-15                 # small imaginary shift to pick the branch of the sqrt


def wavevectors(qa, hbw):
    """Dimensionless wavevectors (everything multiplied by the radius a=R):
    ka = (omega/c)R, k1a = sqrt(eps1)(omega/c)R, u1 = Q1*R, u0 = Q0*R with
    Q1 = sqrt(eps1 k^2 - q^2), Q0 = sqrt(k^2 - q^2)."""
    qa = np.asarray(qa, dtype=complex)
    hbw = np.asarray(hbw, dtype=float)
    ka = (hbw / aux) * R_microns
    k1a = np.sqrt(epsi1 * mu1) * ka
    u1 = np.sqrt(epsi1 * mu1 * ka**2 - qa**2 + 1j * delta)
    u0 = np.sqrt(epsi2 * mu2 * ka**2 - qa**2 + 1j * delta)
    # Branch cut selection to ensure the field decays at infinity
    u0 = np.where(np.imag(u0) < 0, -u0, u0)
    u1 = np.where(np.imag(u1) < 0, -u1, u1)
    return ka, k1a, u1, u0


def bessel_JH(m, u1, u0):
    """J_m(u1), J'_m(u1), H^(1)_m(u0), H^(1)'_m(u0) using the recurrence
    C'_m(z) = C_{m-1}(z) - (m/z) C_m(z) (2 evaluations per function)."""
    J = special.jv(m, u1)
    Jp = special.jv(m - 1, u1) - (m / u1) * J
    H = special.hankel1(m, u0)
    Hp = special.hankel1(m - 1, u0) - (m / u0) * H
    return J, Jp, H, Hp


def M_qm_norm(m, qa, hbw):
    """Column-normalized version of the matrix of Eq. (S21b): columns 1,3 are
    divided by J_m(Q1 a) and columns 2,4 by H^(1)_m(Q0 a), so that
    det(M_qm) = det(M~) * J_m(Q1 a)^2 * H_m^(1)(Q0 a)^2 : same zeros, O(1)
    entries (this is the 4x4 analogue of the ratio form Eq2 used for the TM
    modes).  Broadcasts over qa and hbw; returns shape (..., 4, 4)."""
    ka, k1a, u1, u0 = wavevectors(qa, hbw)
    qa = np.asarray(qa, dtype=complex)
    se = np.sqrt(epsi1)
    J, Jp, H, Hp = bessel_JH(m, u1, u0)
    JpJ = Jp / J
    HpH = Hp / H
    z = np.zeros(np.broadcast(ka, qa).shape, dtype=complex)
    row1 = [se * u1 / k1a + z,        -u0 / ka + z,            z,                     z]
    row2 = [JpJ + z,                  -HpH + z,                m * qa / (k1a * u1) + z, -m * qa / (ka * u0) + z]
    row3 = [z,                        z,                       u1 / k1a + z,          -u0 / ka + z]
    row4 = [se * m * qa / (k1a * u1) + z, -m * qa / (ka * u0) + z, se * JpJ + z,      -HpH + z]
    M = np.array([row1, row2, row3, row4])
    return np.moveaxis(M, [0, 1], [-2, -1])


def modes_hybrid(m, qa, hbw):
    """|det M~_qm|: the quantity to minimize; its zeros are the order-m
    dispersion relation (same role as |Eq2| = modesTM for the TM modes)."""
    return np.abs(np.linalg.det(M_qm_norm(m, qa, hbw)))


def M_qm_and_S(m, qa, hbw):
    """Un-normalized matrix of Eq. (S21b) and source of Eq. (S21c),
    written with all lengths multiplied by the radius a.  Used to obtain the
    Fresnel coefficients [A_qmsp, r_qmsp, A_qmpp, r_qmpp] = M^-1 . S."""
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


# %%

print("Finding the order-m modes by minimizing |det M_qm| in the guided band")

# guided band at fixed q:  q c/sqrt(eps1) < omega < q c ,
# i.e.  qa*aux/(R*sqrt(eps1)) < E < qa*aux/R
E_search_max = 3.5            # eV, upper limit of the search
qa_scan = np.linspace(0.2, 4.0, 950)
NE_col = 700                  # energy points per column before refinement
band_margin = 1e-3            # stay away from the light lines
ACCEPT_ABS = 3e-2             # accept a minimum only if |det M~| < ACCEPT_ABS ...
ACCEPT_REL = 1e-2             # ... and |det M~| < ACCEPT_REL * median of the column
MIN_BRANCH_PTS = 8            # drop spurious short branches
JUMP_TOL = 0.06               # eV, same-branch continuity guard (cf. 0.3 in trace_branch)
GAP_TOL = 6                   # columns a branch is allowed to skip

tol_xatol = 1e-12


def find_branches(m):
    """For each qa, minimize |det M~| over the energy inside the guided band and
    stitch the accepted minima into continuous branches."""
    dqa = qa_scan[1] - qa_scan[0]
    branches = []             # each: dict(qa=[], E=[], f=[])
    for qa in qa_scan:
        E_lo = qa * aux / (R_microns * np.sqrt(re_epsi1)) * (1 + band_margin)
        E_hi = min(qa * aux / R_microns * (1 - band_margin), E_search_max)
        if E_hi <= E_lo:
            continue
        Es = np.linspace(E_lo, E_hi, NE_col)
        vals = modes_hybrid(m, qa, Es)
        med = np.median(vals)
        idx = np.where((vals[1:-1] < vals[:-2]) & (vals[1:-1] < vals[2:]))[0] + 1
        found = []
        for i in idx:
            res = minimize_scalar(lambda E: float(modes_hybrid(m, qa, E)),
                                  bounds=(Es[i - 1], Es[i + 1]), method='bounded',
                                  options={'xatol': tol_xatol})
            if res.fun < ACCEPT_ABS and res.fun < ACCEPT_REL * med:
                found.append((float(res.x), float(res.fun)))
        # attach each accepted minimum to the nearest live branch (or open a new one)
        found.sort()
        used = set()
        for E0, f0 in found:
            best, best_dE = None, JUMP_TOL
            for ib, br in enumerate(branches):
                if ib in used:
                    continue
                if qa - br['qa'][-1] > GAP_TOL * dqa:
                    continue
                dE = abs(E0 - br['E'][-1])
                if dE < best_dE:
                    best, best_dE = ib, dE
            if best is None:
                branches.append({'qa': [qa], 'E': [E0], 'f': [f0]})
                used.add(len(branches) - 1)
            else:
                branches[best]['qa'].append(qa)
                branches[best]['E'].append(E0)
                branches[best]['f'].append(f0)
                used.add(best)
    branches = [br for br in branches if len(br['qa']) >= MIN_BRANCH_PTS]
    branches.sort(key=lambda br: (br['qa'][0], br['E'][0]))
    return branches


all_branches = {}
for m in list_m:
    all_branches[m] = find_branches(m)
    print("  m = %i : %i branches found" % (m, len(all_branches[m])))

# %%

print('Saving the hybrid-mode solutions (dispersion relation)')

os.chdir(pwd)
for m in list_m:
    rows = []
    for ib, br in enumerate(all_branches[m]):
        for qa, E, f in zip(br['qa'], br['E'], br['f']):
            rows.append([ib + 1, qa, E, f])
    rows = np.array(rows)
    info_title = 'hybrid modes (det M_qm = 0, Eq. S21b) of dielectric wg with R = %i nm, m = %i' % (R_nano, m)
    header1 = 'branch     Re(q*R)     energy (eV)     |det M~|     ' + info_title
    np.savetxt('hybrid_modes_m%i_energy_qa' % m + label_info + '.txt', rows,
               fmt='%1.11e', delimiter='\t', header=header1)

# %%

print("Find the intersection between the dispersion relation and the electron line q = omega/v")


def E_e(qa_val):
    return aux * beta * qa_val / R_microns


intersections = {m: [] for m in list_m}
for m in list_m:
    for ib, br in enumerate(all_branches[m]):
        qa = np.asarray(br['qa'], dtype=float)
        E = np.asarray(br['E'], dtype=float)
        ok = np.isfinite(qa) & np.isfinite(E)
        qa, E = qa[ok], E[ok]
        srt = np.argsort(qa)
        qa, E = qa[srt], E[srt]
        if len(qa) < 4:
            continue
        E_br = PchipInterpolator(qa, E, extrapolate=False)

        def h(x):
            return E_br(x) - E_e(x)

        hv = h(qa)
        brackets = np.where(np.sign(hv[:-1]) * np.sign(hv[1:]) < 0)[0]
        for i in brackets:
            q_star = brentq(h, qa[i], qa[i + 1])
            E_star = float(E_br(q_star))
            intersections[m].append((ib + 1, q_star, E_star))
    print("Intersections (branch, qa, E[eV]) for m = %i, beta = %.2fc:" % (m, beta))
    for ib, q_star, E_star in intersections[m]:
        print("   branch %i : qa = %.6g, E = %.6g eV" % (ib, q_star, E_star))

# %%

print('Computing the Fresnel coefficients along the electron line q = omega/v')

# dense energy grid + extra points around each pole (mode crossings)
E_fres_base = np.linspace(0.1, E_search_max, 3000)
for m in list_m:
    extra = [np.linspace(max(E_star - 0.02, 0.05), E_star + 0.02, 600)
             for _, _, E_star in intersections[m]]
    E_fres = np.unique(np.concatenate([E_fres_base] + extra)) if extra else E_fres_base
    qa_fres = (E_fres / aux) * R_microns / beta          # q = omega/v -> qa = ka/beta

    M, S = M_qm_and_S(m, qa_fres, E_fres)
    X = np.linalg.solve(M, S[..., None])[..., 0]         # [A_sp, r_sp, A_pp, r_pp]
    A_sp, r_sp, A_pp, r_pp = X[:, 0], X[:, 1], X[:, 2], X[:, 3]

    data = np.column_stack([E_fres, qa_fres,
                            A_sp.real, A_sp.imag, r_sp.real, r_sp.imag,
                            A_pp.real, A_pp.imag, r_pp.real, r_pp.imag,
                            np.abs(r_sp), np.abs(r_pp)])
    info_title = ('Fresnel coefficients [A_qmsp, r_qmsp, A_qmpp, r_qmpp] = M_qm^-1 . S_qmp '
                  '(Eqs. S21a-S21c) of dielectric wg with R = %i nm, m = %i, '
                  'evaluated on the electron line q = omega/v' % (R_nano, m))
    pole_info = 'poles (electron line crosses branch) at E [eV] = ' + \
                ', '.join('%.6g' % E_star for _, _, E_star in intersections[m])
    header2 = ('energy (eV)     q*R     Re(A_sp)     Im(A_sp)     Re(r_sp)     Im(r_sp)     '
               'Re(A_pp)     Im(A_pp)     Re(r_pp)     Im(r_pp)     |r_sp|     |r_pp|\n'
               + info_title + '\n' + pole_info)
    os.chdir(pwd)
    np.savetxt('fresnel_coeff_m%i_electron_line' % m + label_info + '.txt', data,
               fmt='%1.11e', delimiter='\t', header=header2)

    # keep for the plots
    if m == list_m[0]:
        fres_store = {}
    fres_store[m] = (E_fres, r_sp, r_pp)

# %%

tamfig = [4.1, 3]
tamfig2 = [3.7, 3]
tamfig2 = tamfig
tamletra = 13
tamtitle = 10
tamnum = tamletra
tamlegend = tamletra
labelpady = 3
labelpadx = 2
pad = 2.5
mk = 1
ms = 1
lw = 1.5
hp = 0.5
length_marker = 1.5
dpi = 500

plt.rcParams["mathtext.fontset"] = "cm"

labely = r'Normalized frequency $a\omega/c$'
labelx = r'Normalized wavenumber $q a$'

N = 1000


def fmt(x, pos):
    a, b = '{:.2e}'.format(x).split('e')
    b = int(b)
    return r'$10^{{{}}}$'.format(b)


def clip_plot_elements_to_axes(ax=None):
    """Clip curves/markers/images to the axes rectangle before saving."""
    if ax is None:
        ax = plt.gca()
    artists = []
    artists.extend(ax.lines)
    artists.extend(ax.collections)
    artists.extend(ax.images)
    artists.extend([p for p in ax.patches if p is not ax.patch])
    for artist in artists:
        artist.set_clip_on(True)
        artist.set_clip_path(ax.patch)
        if hasattr(artist, "set_solid_capstyle"):
            artist.set_solid_capstyle("butt")
        if hasattr(artist, "set_dash_capstyle"):
            artist.set_dash_capstyle("butt")
        if hasattr(artist, "set_solid_joinstyle"):
            artist.set_solid_joinstyle("round")
        if hasattr(artist, "set_dash_joinstyle"):
            artist.set_dash_joinstyle("round")
    return ax


list_kz_times_R = np.linspace(0.5, 4, N)
list_energy_eV = np.linspace(0.5, 3.5, N)

# %%

print('Plotting the map of |det M~| on top of the solutions')

X, Y = np.meshgrid(list_kz_times_R, list_energy_eV)

# energy axis used for the light/electron lines
E_line = np.linspace(0, np.max(list_energy_eV), 200)
omegacR_line = E_line * R_microns / aux

limits = [np.min(list_kz_times_R), np.max(list_kz_times_R),
          np.min(list_energy_eV), np.max(list_energy_eV)]
cmap = plt.cm.RdBu
n_color = 21

os.chdir(pwd)
for m in list_m:
    # compute in chunks of rows to keep the memory of the (N,N,4,4) array low
    Z = np.empty((N, N))
    chunk = 50
    for i0 in range(0, N, chunk):
        Z[i0:i0 + chunk, :] = modes_hybrid(m, X[i0:i0 + chunk, :], Y[i0:i0 + chunk, :])

    Z_norm = np.array(Z) / np.max(Z)
    # clip the color scale: |det| diverges as 1/u0^2 on the light line, so the
    # raw max would compress all the structure; the [0.01, 99] percentile
    # window keeps the mode valleys (dark red) and the background visible
    vmin2 = np.percentile(Z_norm, 2.0)
    vmax2 = np.percentile(Z_norm, 98.0)
    Z_norm = np.clip(Z_norm, vmin2, vmax2)
    bounds = np.logspace(np.log10(vmin2), np.log10(vmax2), n_color)
    norm2 = mpl.colors.BoundaryNorm(bounds, cmap.N)

    plt.figure(figsize=tamfig)
    plt.xlabel(labelx, fontsize=tamletra, labelpad=labelpadx - 2)
    plt.ylabel(r'$\hbar\omega$ (eV)', fontsize=tamletra, labelpad=labelpady)
    plt.tick_params(labelsize=tamnum, length=2, width=1, direction="in", which='both', pad=pad)
    im_norm = plt.imshow(Z_norm, extent=limits, cmap=cmap, aspect='auto',
                         interpolation='bicubic', origin='lower', norm=norm2)
    cbar = plt.colorbar(im_norm, fraction=0.046, pad=0.04, orientation='vertical',
                        format=ticker.FuncFormatter(fmt))
    plt.title(r'$m = %i$' % m, fontsize=tamtitle)
    cbar.ax.tick_params(labelsize=tamnum, width=0.1, length=0, pad=2, direction="in")

    for br in all_branches[m]:
        plt.plot(br['qa'], br['E'], '-', lw=2, color='green')

    # light line: q = omega/c  ->  qa = (omega/c)*a
    plt.plot(omegacR_line, E_line, '--', color='black', label=r"$q = \omega/c$")
    plt.plot(omegacR_line * np.sqrt(re_epsi1), E_line, '--', color='black',
             label=r"$q = \sqrt{\epsilon_1}\omega/c$")
    # electron line: q = omega/v  ->  qa = (omega/c)*a / beta
    plt.plot(omegacR_line / beta, E_line, '--', color='red', label=r"$q = \omega/v$")

    for ib, q_star, E_star in intersections[m]:
        plt.plot([q_star], [E_star], "o", color="grey")

    plt.xlim(limits[0], limits[1])
    plt.ylim(limits[2], limits[3])
    clip_plot_elements_to_axes(plt.gca())
    plt.savefig('modes_norm_m%i' % m + label_info + '.png', format='png',
                bbox_inches='tight', pad_inches=0.09, dpi=dpi)
    plt.show()

# %%

print('Plot the Fresnel coefficients along the electron line')

os.chdir(pwd)
for m in list_m:
    E_fres, r_sp, r_pp = fres_store[m]
    plt.figure(figsize=tamfig)
    plt.xlabel(r'$\hbar\omega$ (eV)', fontsize=tamletra, labelpad=labelpadx - 2)
    plt.ylabel(r'$|r_{qm\sigma p}|$', fontsize=tamletra, labelpad=labelpady)
    plt.tick_params(labelsize=tamnum, length=2, width=1, direction="in", which='both', pad=pad)
    plt.semilogy(E_fres, np.abs(r_sp), '-', lw=lw, color='C0', label=r'$|r_{qmsp}|$')
    plt.semilogy(E_fres, np.abs(r_pp), '-', lw=lw, color='C3', label=r'$|r_{qmpp}|$')
    for ib, q_star, E_star in intersections[m]:
        plt.axvline(E_star, ls='--', lw=0.8, color='grey')
    plt.title(r'$m = %i$,  $q = \omega/v$' % m, fontsize=tamtitle)
    plt.legend(markerscale=1, fontsize=tamlegend - 2, frameon=0,
               labelspacing=0.05, handletextpad=0.2, handlelength=1)
    plt.savefig('fresnel_coeff_m%i' % m + label_info + '.png', format='png',
                bbox_inches='tight', pad_inches=0.09, dpi=dpi)
    plt.show()

# %%

print('Plot the dispersion relation of all orders, normalized units')

new_norm = R_nano * 1e-3 / (hb * c)
colors_m = {1: 'green', 2: 'purple', 3: 'orange'}

plt.figure(figsize=tamfig2)
plt.xlabel(labelx, fontsize=tamletra, labelpad=labelpadx)
plt.ylabel(labely, fontsize=tamletra, labelpad=labelpady)

plt.plot(omegacR_line, E_line * new_norm, '--', color='black')
plt.plot(omegacR_line * np.sqrt(re_epsi1), E_line * new_norm, '--', color='black')
plt.plot(omegacR_line / beta, E_line * new_norm, '--', color='red')

for m in list_m:
    col = colors_m.get(m, 'C%i' % m)
    first = True
    for br in all_branches[m]:
        plt.plot(br['qa'], np.array(br['E']) * new_norm, '-', lw=2, color=col,
                 label=(r'$m = %i$' % m) if first else None)
        first = False
    for ib, q_star, E_star in intersections[m]:
        plt.plot([q_star], [E_star * new_norm], "o", ms=4, color="grey")

plt.tick_params(labelsize=tamnum, length=2, width=1, direction="in", which="both", pad=pad)
plt.xlim([-0.1, 4.5])
plt.ylim([-0.05, 3.7])
clip_plot_elements_to_axes(plt.gca())
plt.legend(loc='lower right', markerscale=1, fontsize=tamlegend - 2, frameon=0,
           labelspacing=0.05, handletextpad=0.2, handlelength=1)
plt.savefig('dispersion_relation_all_m' + label_info + '.png',
            format='png', bbox_inches='tight', pad_inches=0.08, dpi=dpi)
plt.savefig('dispersion_relation_all_m' + label_info + '.pdf',
            format='pdf', bbox_inches='tight', pad_inches=0.08, dpi=dpi)
plt.show()

# %%
