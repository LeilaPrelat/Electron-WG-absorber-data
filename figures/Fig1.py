#!/usr/bin/env python3
"""
Fig. 1 (b)-(e): gate-controlled coupling of a bent free electron to a guided mode.

Panel (a) is a schematic (figures/output/final_figures/Fig1.svg).  Parameters: wire radius
a = 200 nm, eps = 12.25 + i Im(eps), electron v/c = 0.7, turning point b = 0.1 a = 20 nm,
gate at d/a = 1, gate voltage V0 = 0.2 V/beta^2 = 0.408 V (theta = 1.493 mrad from SI Eq. S29),
observation point (a, 0, 2 um).

Panels
------
(b) dispersion of the lowest TM (m = 0) guided mode (Im eps = 1e-4), light line,
    material line q = sqrt(eps) omega/c, electron line q = omega/v and their
    crossing a omega_WG/c = 1.097.                        data/Fig1b_dispersion.txt
(c) signed DC potential V^DC(a+b)/V0 at the turning point versus b/a (the wire is at -V0);
    right axis: incidence angle theta that gives that turning point for V0 = 0.408 V.
                                                           data/inputs/potential_profile.txt
(d) |E^ind(r_obs, omega)|^2 (a omega_WG)^2 (V^2) in the mode-pole approximation
    (Im eps = 1e-5) and Lorentzian fit with fixed peak and centre; prints
    gamma_f/omega_WG (4.88e-4; earlier version 5.32e-4).  data/Fig1d_spectrum.txt
(e) radial envelope |E_R(t)| a (1e-4 V) of the time-domain field, from the
    positive-frequency FFT of the spectrum of (d) with a Tukey window (alpha = 0.005),
    shown from -8 to 1 ps as in the paper.

Size: each panel is drawn at the size it has in the assembled figure
(figures/output/final_figures/Fig1.svg), to be imported there at 100 %.  The earlier panels
were made with 13 pt fonts and then scaled in Inkscape by 1.093 (b), 1.139 (c), 1.096 (d) and
1.129 (e), which makes all axes boxes about 88.5 x 64.3 mm; here the axes box is fixed to the
measured size, and fonts, ticks and lines use one scale, 1.092, so that the fonts are uniform:
text 14.2 pt and math 17.8 pt in every panel.  Labels as in the
paper: text in DejaVu Sans, math in Computer Modern at 17.8 pt (the size of the LaTeX snippets
pasted in the earlier figure), so no snippets are needed.

Usage
-----
python figures/Fig1.py              # plot from data/ (a few seconds)
python figures/Fig1.py --recompute  # recompute (b), the trajectory and the spectrum of (d) (~20 s);
                                    # tables go to figures/output/recomputed_data/
Output: figures/output/Fig1b.pdf ... Fig1e.pdf (and .png)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plotstyle as ps  # noqa: E402

# ---------------------------------------------------------------- parameters
A_NM = 200
a = A_NM * 1e-3              # um
a_m = a * 1e-6               # m
BETA = 0.7
RE_EPS = 12.25
B_NORM_A = 0.1               # turning point b/a (20 nm)
V0 = 0.2 / BETA**2           # V (0.408 V), right axis of (c)
X_MAX_SURF = 60.0            # the trajectory runs from b to x - a = 60a (earlier version: 3a)
Z_OBS = 2.0                  # um
E0 = 1.08239                 # hbar omega_WG (eV) for Im eps = 1e-5 (data/inputs/intersections_ImEps1e-05.txt)
DELTA_E = 0.01               # half range of the spectrum (eV)
DELTA_E_PLOT = 0.2 * DELTA_E
NGRID = 2000                 # energies; the tau window is converged (earlier version: T = 3.5 ps, Ntau = 15000)
ALPHA_TUKEY = 0.005
T_PLOT_PS = (-8.0, 1.0)      # time range of (e), as in the paper


# Axes box (pt, spine to spine) of each panel in figures/output/final_figures/Fig1.svg (measured on the page
# rendered at 600 dpi, 16 Dec 2026).  The earlier panels were scaled by 1.093 (b), 1.139 (c), 1.096 (d)
# and 1.129 (e), so their text was 14.2-14.8 pt; here one scale is used for all panels (fonts, ticks and
# lines), that of (b) and (d): text 14.2 pt and math 17.8 pt everywhere.
SCALE = 14.2 / 13
PANEL = {"b": ((249.4, 181.7), SCALE), "c": ((251.3, 183.1), SCALE),
         "d": ((250.0, 182.3), SCALE), "e": ((252.3, 181.9), SCALE)}


class Style:
    """Sizes of the original 13 pt panels multiplied by the scale s of the assembled figure."""

    def __init__(self, s, tick_length=2.0, tick_width=1.0):
        self.s = s
        self.font = ps.FONT * s
        self.lw = 2 * s
        self.pad = ps.PAD * s
        self.labelpadx = ps.LABELPADX * s
        self.labelpady = ps.LABELPADY * s
        self.tick_length = tick_length * s
        self.tick_width = tick_width * s

    def ticks(self, ax):
        ax.tick_params(labelsize=self.font, length=self.tick_length, width=self.tick_width,
                       direction="in", which="both", pad=self.pad)
        for sp in ax.spines.values():
            sp.set_linewidth(0.8 * self.s)


def panel_axes(plt, key, **tick):
    """Figure with one axes box of the size of panel `key` (the margins are cropped on saving)."""
    (w, h), s = PANEL[key]
    m = 90.0
    W, H = (w + 2 * m) / 72, (h + 2 * m) / 72
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([m / 72 / W, m / 72 / H, w / 72 / W, h / 72 / H])
    return fig, ax, Style(s, **tick)


MATH_PT = ps.math_size(ps.FONT * SCALE)     # 17.8 pt, for all the math of Fig. 1 (see plotstyle)


def mixed_label(fig, ax, parts, side, st, labelpad, tick_axis=None):
    """Text (panel font) and math (MATH_PT) label, as in the earlier panels (plotstyle.mixed_label)."""
    return ps.mixed_label(fig, ax, parts, side, labelpad, font=st.font, math_pt=MATH_PT, tick_axis=tick_axis)


def panel_b(plt, recompute, out_data):
    from constants import aux
    from waveguide import electron_line_intersection, trace_branch
    R_microns = a
    if recompute:
        epsi1 = RE_EPS + 1e-4j
        br = trace_branch(1.5, 0.1, np.linspace(4.0, 1e-5, 500), epsi1, R_microns)
        out_data.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_data / "Fig1b_dispersion.txt", br.T, fmt='%1.11e', delimiter='\t',
                   header='Re(kz*R)     Im(kz*R)     energy (eV)     |Eq|TM branch of dielectric wg with R = 200 nm')
        qa, im_qa, E = br[0], br[1], br[2]
    else:
        qa, im_qa, E, _ = np.loadtxt(ROOT / "data" / "Fig1b_dispersion.txt").T
    q_star, E_star, _, _ = electron_line_intersection(qa, im_qa, E, BETA, R_microns)[0]
    norm = R_microns / aux                         # hbar omega (eV) -> a omega / c
    print(f"  (b) crossing: q_WG a = {q_star:.5f}, a omega_WG/c = {E_star * norm:.4f} (paper: 1.097)")

    E_line = np.linspace(0, 3.5, 200)
    omegacR_line = E_line * R_microns / aux
    fig, ax, st = panel_axes(plt, "b")
    ax.plot([q_star], [E_star * norm], "o", color="grey", markersize=6 * st.s, label=r"$a\omega_{\rm WG}/c$")
    ax.plot(omegacR_line, E_line * norm, '--', lw=1.5 * st.s, color='black')
    ax.plot(omegacR_line * np.sqrt(RE_EPS), E_line * norm, '--', lw=1.5 * st.s, color='black')
    ax.plot(omegacR_line / BETA, E_line * norm, '--', lw=1.5 * st.s, color='red')
    ax.plot(qa, E * norm, '-', lw=st.lw, color='green')
    st.ticks(ax)
    ax.set_yticks([0.25, 0.5, 0.75, 1, 1.25, 1.5], ["", "0.5", "", "1.0", "", "1.5"])
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5], ["0", "", "1", "", "2", "", "3", "", "4", "", "5"])
    ax.set_xlim([-0.1, 4.5])
    ax.set_ylim([-0.05, 1.65])
    for art in ax.lines:
        art.set_clip_path(ax.patch)
    ax.legend(loc=[0.5, 0.001], fontsize=MATH_PT, frameon=False, labelspacing=0.05, handletextpad=0.2, handlelength=1)
    mixed_label(fig, ax, ["Normalized wave vector", "$qa$"], "bottom", st, st.labelpadx)
    mixed_label(fig, ax, ["Normalized frequency", r"$a\omega/c$"], "left", st, st.labelpady)
    ps.save(fig, "Fig1b", pad_inches=0.02)


def panel_c(plt):
    from trajectory import C0_of, load_potential_profile
    _, _, V_interp = load_potential_profile(ROOT / "data" / "inputs" / "potential_profile.txt")
    b_vals = np.linspace(1e-5, 0.25, 1200)
    Vb = V_interp(1.0 + b_vals)
    C0 = C0_of(BETA)

    def Vnorm_from_theta(theta_mrad):          # turning-point relation, SI Eq. (S29) without image force
        return C0 * BETA**2 * np.sin(np.asarray(theta_mrad) * 1e-3)**2 / V0

    y_ex = float(V_interp(1.0 + B_NORM_A))
    theta_ex = np.arcsin(np.sqrt(y_ex * V0 / C0 / BETA**2)) * 1e3
    print(f"  (c) V^DC(a+b)/V0 = {-y_ex:.5f} at b/a = {B_NORM_A} -> theta = {theta_ex:.4f} mrad for V0 = {V0:.4f} V")

    # Signed potential, as in SI Sec. S6 and Fig. S5(c): the wire is at -V0, so V^DC(a+b, 0)/V0 < 0
    # (x = y = 0 on the wire axis; V_interp gives -V^DC/V0).
    fig, ax, st = panel_axes(plt, "c")
    ax.plot(b_vals, -Vb, color="k", linewidth=st.lw, solid_capstyle="butt")
    ax.plot([B_NORM_A], [-y_ex], "o", color="grey", markersize=8 * st.s)
    ax.set_xlim(0.0, 0.25)
    # limits as in the paper: [-1.00, -0.90], widened by 3 % of the data range if the curve leaves it
    lo, hi = (-Vb).min(), (-Vb).max()
    marg = 0.03 * (hi - lo)
    ax.set_ylim(min(-1.00, lo - marg), max(-0.90, hi + marg))
    st.ticks(ax)
    m = "\N{MINUS SIGN}"                    # no label at -1.00: it would touch the 0.00 of the b/a axis
    ax.set_yticks([-1.00, -0.98, -0.96, -0.94, -0.92, -0.90], ["", f"{m}0.98", f"{m}0.96", f"{m}0.94", f"{m}0.92", f"{m}0.90"])
    ax.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25], ["0.00", "0.05", "0.10", "0.15", "0.20", "0.25"])
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    th_ticks = np.array([1.44, 1.46, 1.48, 1.50, 1.52])                  # as in the paper
    y_ticks = -Vnorm_from_theta(th_ticks)
    ok = (y_ticks >= ax.get_ylim()[0]) & (y_ticks <= ax.get_ylim()[1])
    ax2.set_yticks(y_ticks[ok])
    ax2.set_yticklabels([f"{t:.2f}" for t in th_ticks[ok]])
    st.ticks(ax2)
    for art in ax.lines:
        art.set_clip_path(ax.patch)
    mixed_label(fig, ax, ["Turning point", "$b/a$"], "bottom", st, st.labelpadx)
    mixed_label(fig, ax, [r"$V^{\rm DC}(a+b)/V_0$"], "left", st, st.labelpady)
    mixed_label(fig, ax, [r"$\theta$", "(mrad)"], "right", st, st.labelpady, tick_axis=ax2)
    ps.save(fig, "Fig1c", pad_inches=0.01)


def fig1_trajectory(out_data):
    """
    Bent trajectory of Fig. 1, as in the original single-velocity scripts
    (turning_point_from_potential.py, electron_trajectory.py): V0(theta) on 1000
    angles in [0.05, 4] mrad (stored with 10 decimals), theta = grid point closest
    to V0 = 0.2 V, x/a from b to 4 a (2000 points per branch, uniform in sqrt(x - b)).
    The velocity scans use the angle grid [0.01, 2.5] mrad instead.
    """
    from trajectory import fig1_angle, load_potential_profile, trajectory_xt
    _, _, V_interp = load_potential_profile(ROOT / "data" / "inputs" / "potential_profile.txt")
    theta, V0_used = fig1_angle(BETA, B_NORM_A, V_interp, A_NM, V0)
    t, x = trajectory_xt(BETA, theta, B_NORM_A, V_interp, A_NM, X_MAX_SURF)
    out_data.mkdir(parents=True, exist_ok=True)
    name = trajectory_name(theta)
    np.savetxt(out_data / name, np.column_stack([t, x]), header="t (s) x/a")
    print(f"  trajectory: theta = {theta:.7f} mrad, V0 = {V0_used:.7f} V -> {out_data / name}")
    ref_path = ROOT / "data" / "inputs" / name
    if ref_path.exists():
        ref = np.loadtxt(ref_path)
        print(f"  trajectory: max relative difference of t with data/inputs: "
              f"{np.max(np.abs(t - ref[:, 0])) / np.max(np.abs(ref[:, 0])):.1e}, "
              f"max |x/a difference| = {np.max(np.abs(x - ref[:, 1])):.1e}")
    return t, x


def trajectory_name(theta_mrad):
    return f"trajectory_Fig1_beta{BETA:.3f}_theta{theta_mrad:.3f}mrad.txt"


def spectrum(recompute, out_data):
    """E_R(omega), E_z(omega) (V s/m) on hbar omega in E0 +- 10 meV."""
    if not recompute:
        E, reR, imR, reZ, imZ = np.loadtxt(ROOT / "data" / "Fig1d_spectrum.txt", comments="#").T
        return E, reR + 1j * imR, reZ + 1j * imZ
    from ppa_field import (Eind_PPA_spectrum_vectorized_medium2, converged_tau_window, ntau_for_window,
                           trajectory_on_tau_grids)
    from waveguide import pole_and_residue_from_table
    epsi1 = RE_EPS + 1e-5j
    t, x = fig1_trajectory(out_data)
    T_window = converged_tau_window(t, x, a, BETA, E0)
    n_tau = ntau_for_window(T_window)
    x_L, x_R = trajectory_on_tau_grids(t, x, a, BETA, Z_OBS, T_window, n_tau)
    disp = np.loadtxt(ROOT / "data" / "inputs" / "dispersion_TM0_ImEps1e-05.txt")
    qp_of_E, Rp_of_E = pole_and_residue_from_table(disp, epsi1, a)
    E = np.linspace(E0 - DELTA_E, E0 + DELTA_E, NGRID)
    print(f"  (d) computing the spectrum ({NGRID} energies x {n_tau} times, tau window +-{T_window * 1e12:.1f} ps) ...")
    E, ER, Ez = Eind_PPA_spectrum_vectorized_medium2(E, BETA, a, Z_OBS, x_L, x_R, T_window, n_tau,
                                                     qp_of_E, Rp_of_E, units="SI")
    out_data.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_data / "Fig1d_spectrum.txt", np.column_stack([E, ER.real, ER.imag, Ez.real, Ez.imag]),
               header="energy (eV), Re E_R, Im E_R, Re E_z, Im E_z (V s/m); R = a, z = 2 um, v/c = 0.7, "
                      f"b = {B_NORM_A:g} a, tau window +-{T_window * 1e12:.2f} ps")
    ref = np.loadtxt(ROOT / "data" / "Fig1d_spectrum.txt", comments="#")
    print("  (d) max relative difference of |E|^2 with data/Fig1d_spectrum.txt: %.2e" % np.max(np.abs(
        (np.abs(ER)**2 + np.abs(Ez)**2) / (ref[:, 1]**2 + ref[:, 2]**2 + ref[:, 3]**2 + ref[:, 4]**2) - 1)))
    return E, ER, Ez


def panel_d(plt, E, ER, Ez):
    from scipy.optimize import curve_fit
    from constants import hb
    from ppa_field import lorentzian
    y = (np.abs(ER)**2 + np.abs(Ez)**2) * (a_m * E0 / hb)**2      # V^2
    A_fixed = y[np.argmax(y)]
    mask = y > A_fixed / 2
    w_init = max(0.5 * (E[mask].max() - E[mask].min()), 1e-6)
    w_fit, _ = curve_fit(lambda e, w: lorentzian(e, A_fixed, E0, w), E, y, p0=[w_init],
                         bounds=([1e-6], [0.02]), maxfev=50000)
    w_fit = float(w_fit[0])
    fit = lorentzian(E, A_fixed, E0, w_fit)
    print(f"  (d) peak = {A_fixed:.2f} V^2, hbar gamma_f = {2 * w_fit * 1e3:.5f} meV, "
          f"gamma_f/omega_WG = {2 * w_fit / E0:.3e} (earlier version: 5.32e-4)")

    x = E / E0
    half = fit.min() + 0.5 * (fit.max() - fit.min())
    ip = np.argmax(fit)
    il = np.where(fit[:ip] <= half)[0][-1]
    ir = ip + np.where(fit[ip:] <= half)[0][0]
    xl = np.interp(half, [fit[il], fit[il + 1]], [x[il], x[il + 1]])
    xr = np.interp(half, [fit[ir], fit[ir - 1]], [x[ir], x[ir - 1]])

    fig, ax, st = panel_axes(plt, "d", tick_length=3.5, tick_width=0.8)   # matplotlib default ticks, as in the paper
    ax.plot(x, y, lw=st.lw, color="blue")
    ax.plot(x, fit, "--", lw=st.lw, color="black", label="Lorentzian fit")
    # full width at half maximum of the fit: double arrow and label, as in the paper
    ax.annotate("", xy=(xl, half), xytext=(xr, half),
                arrowprops=dict(arrowstyle="<|-|>,head_length=0.55,head_width=0.22", color="black",
                                lw=0.8 * st.s, shrinkA=0, shrinkB=0, mutation_scale=11 * st.s))
    ax.annotate(r"$\gamma_f/\omega_{\rm WG}$", xy=(xr, half), xytext=(5 * st.s, 0), textcoords="offset points",
                fontsize=MATH_PT, ha="left", va="center")
    st.ticks(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0.52, 1.0), markerscale=0.7, fontsize=st.font, frameon=False,
              labelspacing=0.3, handletextpad=0.2, handlelength=0.7)
    ax.set_xlim([1 - DELTA_E_PLOT / E0, 1 + DELTA_E_PLOT / E0])
    mixed_label(fig, ax, ["Photon frequency", r"$\omega/\omega_{\rm WG}$"], "bottom", st, 4.0 * st.s)
    mixed_label(fig, ax, [r"$|\mathbf{E}^{\rm ind}|^2\times(a\omega_{\rm WG})^2\ ({\rm V}^2)$"], "left", st, 4.0 * st.s)
    ps.save(fig, "Fig1d")


def panel_e(plt, E, ER):
    from ppa_field import apply_window_to_spectrum, ift_pos_omega_to_time_fft_embed
    t, ER_t_plus, *_ = ift_pos_omega_to_time_fft_embed(E, apply_window_to_spectrum(ER, alpha=ALPHA_TUKEY))
    t_fs = t * 1e15
    full = np.abs(ER_t_plus) * a_m * 1e4                           # units of 1e-4 V
    i0, i1 = np.argmin(np.abs(t_fs - T_PLOT_PS[0] * 1e3)), np.argmin(np.abs(t_fs - T_PLOT_PS[1] * 1e3)) + 1
    env = full[i0:i1]
    print(f"  (e) max |E_R| a = {full.max():.2f} x 1e-4 V at t = {t_fs[np.argmax(full)] * 1e-3:.3f} ps; "
          f"plotted from {T_PLOT_PS[0]} ps, where it is {100 * env[0] / full.max():.1f} % of the maximum")
    fig, ax, st = panel_axes(plt, "e")
    ax.plot(t_fs[i0:i1] * 1e-3, env, "-", lw=st.lw, color="black")
    st.ticks(ax)
    m = "\N{MINUS SIGN}"
    ax.set_xticks(range(-8, 2), [f"{m}8", "", f"{m}6", "", f"{m}4", "", f"{m}2", "", "0", ""])   # as in the paper
    mixed_label(fig, ax, ["Time", "$t$", "(ps)"], "bottom", st, st.labelpadx)
    mixed_label(fig, ax, [r"$|\mathcal{E}_R|a\ (10^{-4}\ {\rm V})$"], "left", st, st.labelpady)
    ps.save(fig, "Fig1e")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recompute", action="store_true", help="recompute (b) and the spectrum of (d), (e)")
    ap.add_argument("--show", action="store_true", help="open the figures")
    args = ap.parse_args()
    ps.use_backend(args.show)
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"          # math in Computer Modern, as in the paper
    out_data = ps.OUT / "recomputed_data"
    print("Fig. 1")
    panel_b(plt, args.recompute, out_data)
    panel_c(plt)
    E, ER, Ez = spectrum(args.recompute, out_data)
    panel_d(plt, E, ER, Ez)
    panel_e(plt, E, ER)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
