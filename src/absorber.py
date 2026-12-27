"""
Small absorbing particle driven by the waveguided field (Fig. 3, Eqs. 3-4) or
directly by the electron (N_0).  Gaussian units (cm, statC, erg), photon
energies in eV.  Functions copied from plot_Nabs_with_lorentzian_fit_vs_beta_*.py.

* alpha(omega) = a_p^3 omega_p^2 / [omega_p^2 - omega(omega + i gamma_p)]
* N_WG = (1/(pi hbar omega_WG)) int domega omega Im{alpha} |E(r_p, omega)|^2    (Eq. 3)
* N_WG ~ a_p^3 A omega_p (gamma_f+gamma_p) / (4 hbar [(omega_WG-omega_p)^2 + (gamma_f+gamma_p)^2/4])  (Eq. 4)
* N_0  ~ 2 alpha c a_p omega_p / v^2   (field of a straight electron at R = a_p)

Radiative reaction: with radiative=True the
polarizability is alpha_rad = 1/(1/alpha - 2 i k^3/3), whose width is gamma_p + gamma_rad with
gamma_rad = (2/3)(omega_p a_p/c)^3 omega_p, and the loss factor counts only the absorbed
(non-radiative) part, Im{alpha_rad} - (2k^3/3)|alpha_rad|^2.  gamma_p is then the non-radiative
width.  For a_p = 20 nm, hbar gamma_rad = 0.95 meV at hbar omega_p = 1.08 eV.  radiative=False
gives the model without it (Im{alpha}, no radiative width).
"""
import numpy as np
from scipy.special import k0, k1

from constants import alpha, aux, c, eV_to_erg, hb

e_statC = 4.803204712570263e-10   # electron charge (statC)
c_cm = c * 1e-4                    # c in cm/s


def alpha_small_particle(hbw, a_sph_cm, hbw_p, hbw_gamma_p):
    """Lorentzian polarizability (cm^3) of a particle of radius a_sph_cm, resonance hbw_p, width hbw_gamma_p (eV)."""
    num = a_sph_cm**3 * hbw_p**2
    den = hbw_p**2 - hbw * (hbw + 1j * hbw_gamma_p)
    return num / den


def hbar_gamma_rad(hbw_p, a_sph_cm):
    """Radiative width hbar gamma_rad = (2/3)(omega_p a_p/c)^3 hbar omega_p (eV) of the model polarizability."""
    k_p = hbw_p / aux * 1e4                          # omega_p/c in 1/cm
    return (2.0 / 3.0) * (k_p * a_sph_cm)**3 * hbw_p


def absorption_loss(hbw, a_sph_cm, hbw_p, hbw_gamma_p, radiative=True):
    """
    Loss factor (cm^3) of Eq. (3): Im{alpha} (no radiative reaction, radiative=False) or, with radiative
    reaction, the absorbed part Im{alpha_rad} - (2k^3/3)|alpha_rad|^2, alpha_rad = 1/(1/alpha - 2ik^3/3).
    """
    al = alpha_small_particle(hbw, a_sph_cm, hbw_p, hbw_gamma_p)
    if not radiative:
        return np.imag(al)
    k = np.asarray(hbw) / aux * 1e4                  # omega/c in 1/cm
    al_rad = 1.0 / (1.0 / al - 2j * k**3 / 3.0)
    return np.imag(al_rad) - 2.0 * k**3 * np.abs(al_rad)**2 / 3.0


def analytical_Nabs_from_overlap(Af, hbw_WG, gf, hbw_p, hbw_gamma, a_sph_cm, radiative=False):
    """
    Eq. (4): overlap of the Lorentzian field spectrum
    |E|^2 ~ Af (gf/2)/[(E-hbw_WG)^2 + (gf/2)^2] (Af in Gaussian units x eV, gf = FWHM in eV)
    with the particle Lorentzian; returns the number of absorbed photons.
    The extra 1/2 comes from extending the omega integral to (-inf, inf).
    With radiative=True the particle width is gamma_p + gamma_rad and only the fraction
    gamma_p/(gamma_p + gamma_rad) is absorbed.
    """
    omega_p = hbw_p / hb
    g_rad = hbar_gamma_rad(hbw_p, a_sph_cm) if radiative else 0.0
    half_f = 0.5 * gf
    half_p = 0.5 * (hbw_gamma + g_rad)
    gsum2 = half_f + half_p
    overlap = Af * (omega_p / hb) * gsum2 / ((hbw_WG - hbw_p)**2 + gsum2**2)
    Eabs_ana_erg = a_sph_cm**3 * overlap * hbw_gamma / (hbw_gamma + g_rad)
    return Eabs_ana_erg / eV_to_erg / 2


def gamma_rel(beta):
    return 1.0 / np.sqrt(1.0 - beta**2)


def electron_field_direct_gaussian(energy_eV, beta, R_obs_um, z_obs_um):
    """
    Field of a straight electron moving along z, at distance R_obs_um (um) from
    its path and longitudinal position z_obs_um (um), in Gaussian
    frequency-domain units.  Returns E_R, E_z.
    """
    energy_eV = np.asarray(energy_eV, dtype=float)
    grel = gamma_rel(beta)
    v_cm = beta * c_cm
    R_obs_cm = R_obs_um * 1e-4
    rho_cm = np.maximum(np.abs(R_obs_cm), 1e-12 * 1e-4)
    omega = energy_eV / hb
    omegac = energy_eV / aux
    arg = omega * rho_cm / (v_cm * grel)
    phase = np.exp(1j * omegac * z_obs_um / beta)
    pref = 2.0 * e_statC * omega / (v_cm**2 * grel)
    Ez_dir = pref * (1j / grel) * k0(arg) * phase
    ER_dir = -pref * k1(arg) * phase
    return ER_dir, Ez_dir


def integrand_Eabs_electron_vectorized(omega_array, beta, a_sph_cm, hbw_p, hbw_gamma_p, R, z, radiative=False):
    """(1/pi) omega |E_direct|^2 x loss factor: integrand of the direct-excitation absorbed energy (erg s)."""
    hbw = omega_array * hb
    ER_vals, Ez_vals = electron_field_direct_gaussian(hbw, beta, R, z)
    Etot_sq_vals = np.abs(ER_vals)**2 + np.abs(Ez_vals)**2
    loss_factor = absorption_loss(hbw, a_sph_cm, hbw_p, hbw_gamma_p, radiative)
    return omega_array * Etot_sq_vals * loss_factor / np.pi


def analytical_N0(a_p_um, beta, hbw_p, hbw_gamma_p=None, radiative=False):
    """
    N_0 = 2 alpha a_p (omega_p/c) / beta^2 (direct excitation at R = a_p).  With radiative=True it
    is multiplied by the absorbed fraction gamma_p/(gamma_p + gamma_rad) (the electron's spectrum is
    flat over the particle line, so only the area of the absorbed loss factor matters).
    """
    omegac_p = hbw_p / aux
    N0 = 2 * alpha * a_p_um * omegac_p / (beta**2)
    if radiative:
        g_rad = hbar_gamma_rad(hbw_p, a_p_um * 1e-4)
        N0 *= hbw_gamma_p / (hbw_gamma_p + g_rad)
    return N0
