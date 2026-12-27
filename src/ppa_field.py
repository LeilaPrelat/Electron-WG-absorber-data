"""
Electron-induced field outside the wire in the mode-pole (polariton-pole)
approximation, SI Eqs. (S19)-(S20), and the spectral post-processing used in
the paper (Lorentzian fit, slowly varying envelope).

For each photon energy the induced field at the observation point (R, 0, z) is
the integral over the electron time tau of the guided-mode pole contribution:
the +q_WG pole for tau < z/v (the electron is upstream of the observation
point) and the -q_WG pole for tau > z/v, with the bent trajectory x_e(tau)
entering through K0(Delta x_e).  The functions are copied without changes from
``electric_field_PPA_aux.py`` and ``E_temporal_field_with_PPA_medium2.py``.

Units: lengths in um, energies in eV, tau in s.  ``units="SI"`` returns
E(omega) in V s/m (Fig. 1, Fig. 2), ``units="gaussian"`` in statV s/cm (Fig. 3).
"""
import numpy as np
from scipy.signal.windows import tukey
from scipy.special import kv

from constants import aux, c, hb

# unit conversions (from E_temporal_field_with_PPA_medium2.py)
eps0 = 8.8541878128e-12
e_SI = 1.602176634e-19
ke = 1 / (4 * np.pi * eps0)
conv_eunit_per_um2_to_Vm = ke * e_SI * 1e12        # (1 e / um^2) -> V/m
e_gaussian = 4.803 * 1e-10                         # statC
conv_eunit_per_um2_to_gaussian = e_gaussian * 1e8  # (1 e / um^2) -> statV/cm


# ---------------------------------------------------------------------------
# helpers (electric_field_PPA_aux.py)
# ---------------------------------------------------------------------------
def sqrt_phys(z):
    """Branch choice: flip sign so Im(sqrt) >= 0 (outgoing/evanescent convention)."""
    w = np.asarray(np.sqrt(z))
    return np.where(np.imag(w) < 0, -w, w)


def QR_of_q(qR, omegacR):
    """QR = sqrt((k R)^2 - (q R)^2 + i0+), with a tiny +i shift for stability."""
    scale = abs(omegacR**2) + abs((qR)**2) + 1.0
    delta = 1e-14 * scale
    return sqrt_phys(omegacR**2 - qR**2 + 1j * delta)


def K0prime(x):
    """d/dx K0(x) = -K1(x)."""
    return -kv(1, x)


def f_eq19b_pole_plus_medium2_vec(omegac, beta, R, z, tau_arr, x_e_arr, qp, Rp):
    """
    +q_WG pole contribution (tau < z/v) to the radial and z components of the
    tau-integrand at the observation point (R, z) for electron positions
    x_e_arr(tau_arr).  Lengths in um.
    """
    tau_arr = np.asarray(tau_arr)
    x_e_arr = np.asarray(x_e_arr)
    k = omegac
    omegacR = k * R
    v = beta * c
    s = z - v * tau_arr
    qpR = qp * R
    xeR = x_e_arr / R
    QpR = QR_of_q(qpR, omegacR)         # same for +-qp
    Delta_pR = -1j * QpR
    K0_R = kv(0, Delta_pR)
    K0_xe = kv(0, Delta_pR * xeR)
    K0p_R = K0prime(Delta_pR)
    pref0 = (4.0) / (np.pi**2 * omegacR) * (Delta_pR * Rp) * K0_xe
    e = np.exp(1j * qp * s)
    fR = pref0 * (qpR * K0p_R) * e
    fZ = 1j * pref0 * (Delta_pR * K0_R) * e
    return fR / R, fZ / R


def f_eq19b_pole_minus_medium2_vec(omegac, beta, R, z, tau_arr, x_e_arr, qp, Rp):
    """-q_WG pole contribution (tau > z/v); same conventions as the + pole."""
    tau_arr = np.asarray(tau_arr)
    x_e_arr = np.asarray(x_e_arr)
    k = omegac
    omegacR = k * R
    v = beta * c
    s = z - v * tau_arr
    qpR = qp * R
    xeR = x_e_arr / R
    QpR = QR_of_q(qpR, omegacR)
    Delta_pR = -1j * QpR
    K0_R = kv(0, Delta_pR)
    K0_xe = kv(0, Delta_pR * xeR)
    K0p_R = K0prime(Delta_pR)
    pref0 = (4.0) / (np.pi**2 * omegacR) * (Delta_pR * Rp) * K0_xe
    e = np.exp(-1j * qp * s)
    fR = -pref0 * (qpR * K0p_R) * e     # sign flip of the radial component
    fZ = 1j * pref0 * (Delta_pR * K0_R) * e
    return fR / R, fZ / R


# ---------------------------------------------------------------------------
# E(omega) by tau-integration (E_temporal_field_with_PPA_medium2.py)
# ---------------------------------------------------------------------------
def tau_grids(beta, z, T, Ntau):
    """
    Time grids used for the tau integral: [-T, z/v] (Ntau_left points, + pole)
    and (z/v, T] (Ntau - Ntau_left points, - pole).  T in s, z in um.
    """
    t_cut = z / (beta * c)
    Ntau_left = int(Ntau * (t_cut - (-T)) / (2 * T))
    Ntau_right = Ntau - Ntau_left
    tau_left = np.linspace(-T, t_cut, Ntau_left, endpoint=True)
    tau_right = np.linspace(t_cut, T, Ntau_right + 1, endpoint=True)[1:]
    return tau_left, tau_right


DTAU = 0.6e-15            # tau step (s): 2 T / Ntau of the earlier scans (T = 3 ps, Ntau = 10^4)
TAU_REL = 1e-5            # default threshold of converged_tau_window (error ~1e-5 in peak and width)


def converged_tau_window(t_traj, x_traj_over_a, a, beta, E0_eV, rel=TAU_REL):
    """
    Half width T (s) of the tau window [-T, T]: the time after the turning point at which the
    coupling factor K0(Delta x_e(tau)) of Eq. (S19), with Delta = (omega/c)/(beta gamma) at the
    phase-matched energy E0_eV, has fallen to `rel` times its value at the turning point.
    Raises ValueError if the trajectory is too short to reach that point.

    A fixed window of T = 3 ps truncates the spectra, strongly at high velocity.
    """
    from scipy.special import k0e
    t = np.asarray(t_traj)
    x_um = np.asarray(x_traj_over_a) * a
    Delta = (E0_eV / aux) * np.sqrt(1.0 - beta**2) / beta          # 1/um
    zarg = Delta * x_um
    z0 = zarg.min()
    log_ratio = np.log(k0e(zarg) / k0e(z0)) - (zarg - z0)            # log K0(z)/K0(z0)
    below = (t >= 0) & (log_ratio <= np.log(rel))
    if not np.any(below):
        raise ValueError(f"trajectory too short for the tau window at v/c = {beta:.3f}: K0 ratio "
                         f"{np.exp(log_ratio[-1]):.1e} at its end (x/a = {x_traj_over_a[-1]:.1f}), need {rel:g}")
    return float(t[below][0])


def ntau_for_window(T, dtau=DTAU):
    """Number of tau points for the window [-T, T] at the step dtau."""
    return int(np.ceil(2.0 * T / dtau))


def Eind_PPA_spectrum_vectorized_medium2(energy_list_eV, beta, R, z,
                                         x_e_tau_left, x_e_tau_right, T, Ntau,
                                         qp_of_E, Rp_of_E, units="SI"):
    """
    Induced field E_R(omega), E_z(omega) at (R, 0, z) in the mode-pole
    approximation, for the electron positions x_e(tau) sampled on tau_grids().

    energy_list_eV: photon energies (eV); beta = v/c; R, z in um;
    x_e_tau_left/right: x_e (um) on the left/right tau grids; T (s) half window;
    qp_of_E, Rp_of_E: pole (1/um) and residue as functions of E (or arrays).
    Returns (energy_list_eV, E_R, E_z).
    """
    energy_list_eV = np.asarray(energy_list_eV)
    omegac_list = energy_list_eV / aux
    omega_list = omegac_list * c

    qp_arr = qp_of_E(energy_list_eV) if callable(qp_of_E) else np.asarray(qp_of_E)
    Rp_arr = Rp_of_E(energy_list_eV) if callable(Rp_of_E) else np.asarray(Rp_of_E)

    E_omega_R = np.zeros_like(omegac_list, dtype=complex)
    E_omega_z = np.zeros_like(omegac_list, dtype=complex)

    tau_left, tau_right = tau_grids(beta, z, T, Ntau)
    x_e_tau_left = np.asarray(x_e_tau_left)
    x_e_tau_right = np.asarray(x_e_tau_right)

    for i in range(len(energy_list_eV)):
        omegac = omegac_list[i]
        omega = omega_list[i]
        qp = qp_arr[i]
        Rp = Rp_arr[i]
        fR_left, fZ_left = f_eq19b_pole_plus_medium2_vec(omegac, beta, R, z, tau_left, x_e_tau_left, qp, Rp)
        fR_right, fZ_right = f_eq19b_pole_minus_medium2_vec(omegac, beta, R, z, tau_right, x_e_tau_right, qp, Rp)
        phase_left = np.exp(1j * omega * tau_left)
        phase_right = np.exp(1j * omega * tau_right)
        E_left_R = np.trapz(fR_left * phase_left, tau_left)
        E_left_Z = np.trapz(fZ_left * phase_left, tau_left)
        E_right_R = np.trapz(fR_right * phase_right, tau_right)
        E_right_Z = np.trapz(fZ_right * phase_right, tau_right)
        E_omega_R[i] = E_left_R + E_right_R
        E_omega_z[i] = E_left_Z + E_right_Z

    conv_factor = conv_eunit_per_um2_to_gaussian if units == "gaussian" else conv_eunit_per_um2_to_Vm
    extra_factor = np.pi * beta
    return energy_list_eV, E_omega_R * extra_factor * conv_factor, E_omega_z * extra_factor * conv_factor


def trajectory_on_tau_grids(t_traj, x_traj_over_a, a, beta, z, T, Ntau):
    """
    Interpolate a trajectory file (t in s, x/a measured from the wire axis) onto
    the two tau grids; returns x_e (um) on the left and right grids.
    """
    from scipy.interpolate import interp1d
    x_interp = interp1d(t_traj, x_traj_over_a, kind="linear", bounds_error=True)
    tau_L, tau_R = tau_grids(beta, z, T, Ntau)
    return x_interp(tau_L) * a, x_interp(tau_R) * a


# ---------------------------------------------------------------------------
# spectral post-processing
# ---------------------------------------------------------------------------
def lorentzian(E, A, E0, w):
    """Peak-normalized Lorentzian A/(1 + ((E-E0)/w)^2); w is the half width (HWHM)."""
    return A / (1.0 + ((E - E0) / w)**2)


def lorentzian_E(E, A, E0_fit, gamma_fit):
    """Area-normalized Lorentzian of Eq. (2): A (gamma/2)/((E-E0)^2 + (gamma/2)^2), gamma = FWHM."""
    g2 = gamma_fit / 2.0
    return A * g2 / ((E - E0_fit)**2 + g2**2)


def apply_window_to_spectrum(E_pos_omega, alpha=0.1):
    """Tukey window on the spectrum (soft spectral cut-off before the FFT)."""
    return E_pos_omega * tukey(len(E_pos_omega), alpha=alpha)


def ift_pos_omega_to_time_fft_embed(energy_list_eV, E_pos_omega, pad_to_zero=True):
    """
    E_plus(t) = int_0^inf domega/(2 pi) E(omega) e^{-i omega t} from samples on a
    uniform positive-frequency grid, embedded in a grid omega_k = k domega that
    starts at omega = 0 (zeros below the first sample).
    Returns t (s), E_plus(t), dt, domega, k0, E_grid.
    """
    energy_list_eV = np.asarray(energy_list_eV, float)
    E_pos_omega = np.asarray(E_pos_omega, complex)
    omega_pos = energy_list_eV / hb
    dw = omega_pos[1] - omega_pos[0]
    if not np.allclose(np.diff(omega_pos), dw, rtol=1e-6, atol=0):
        raise ValueError("energy_list_eV must be uniformly spaced in omega for FFT embedding.")
    w_min = omega_pos[0]
    if pad_to_zero:
        k0 = int(np.rint(w_min / dw))
        if k0 < 1:
            k0 = 1
    else:
        k0 = 1
    Np = len(omega_pos)
    N = k0 + Np
    E_grid = np.zeros(N, dtype=complex)
    E_grid[k0:k0 + Np] = E_pos_omega
    dt = 2 * np.pi / (N * dw)
    t = (np.arange(N) - N // 2) * dt
    E_plus = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(E_grid))) * (N * dw / (2 * np.pi))
    return t, E_plus, dt, dw, k0, E_grid
