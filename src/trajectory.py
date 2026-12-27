"""
DC electrostatics of the gated wire and the bent electron trajectory
(SI Secs. S5-S6).

* ``run_bem`` compiles/runs the boundary-element solver
  ``simulations/dc_potential/b.cpp`` (surface charge of a wire in front of a
  grounded plane, method of images).
* ``potential_from_density`` rebuilds V_DC(x, y)/V0 from that surface charge
  with the same (mirror) image kernel as b.cpp.
* ``wire_plane_potential`` is the exact potential of a PEC wire in front of a
  grounded plane (two line charges), used to check the BEM.
* ``load_potential_profile`` reads the tabulated -V_DC(x, 0)/V0 used for every
  trajectory of the paper (data/inputs/potential_profile.txt).
* ``V0_theta_curve`` is the turning-point condition of SI Eq. (S29) linking the
  gate voltage V0 and the incidence angle theta for a turning point b.
* ``trajectory_xt`` integrates dx/dt (SI Eq. S28), giving x(t) on both branches
  of the trajectory.

Lengths: x/a (from the wire axis), a and b in nm; t in s; V0 in V.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from constants import c, me_c2_eV

ROOT = Path(__file__).resolve().parents[1]
BEM_DIR = ROOT / "simulations" / "dc_potential"
cte_e = 1.43996          # e^2 in eV nm (image-force threshold estimate)


# ---------------------------------------------------------------------------
# boundary-element solver (C++)
# ---------------------------------------------------------------------------
def bem_executable(build_dir=None):
    """Compile simulations/dc_potential/b.cpp (once) and return the executable path."""
    build_dir = Path(build_dir) if build_dir else BEM_DIR / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "b.out"
    src = BEM_DIR / "b.cpp"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        if shutil.which("g++") is None:
            raise RuntimeError("g++ not found: needed to compile simulations/dc_potential/b.cpp")
        subprocess.run(["g++", "-O2", "-w", "-o", str(exe), str(src)], check=True, cwd=BEM_DIR)
    return exe


def run_bem(eta_code, N=200, exe=None):
    """
    Surface charge of the wire for a centre-to-gate distance D = eta_code*a
    (eta_code = 1 + d/a, with d the surface-to-gate gap used in the SI).
    Returns the b.cpp angle theta (deg, -90..90 over half the wire; the point
    sin(theta) = -1 faces the gate) and the BEM charge density n(theta).
    """
    exe = exe or bem_executable()
    out = subprocess.run([str(exe), str(float(eta_code)), str(int(N))],
                         capture_output=True, text=True, check=True).stdout
    theta, n = np.loadtxt(out.strip().splitlines()).T
    return theta, n


def potential_from_density(x_over_a, y_over_a, theta_deg, density, eta_image):
    """
    V_DC(x, y)/V0 at (x/a, y/a) of the b.cpp surface charge ``density`` (on the
    b.cpp angles theta_deg, points (sin, cos) of half the wire; the other half is
    obtained by y -> -y, as in b.cpp) plus its mirror image across the gate
    plane x = -eta_image (image point (-sin - 2 eta, cos)).
    b.cpp solves (1/2pi) int dfi' n(fi') log(r_img^2/r^2) = 1 on the wire, so the
    same integral gives V/V0 directly (1 on the wire, 0 on the gate).  This
    analytic normalization is more accurate than dividing by the value computed
    on the wire, where the midpoint sum meets the log singularity (7e-4 error for N = 200).
    """
    theta_rad = np.deg2rad(theta_deg)
    dtheta = np.deg2rad(theta_deg[1] - theta_deg[0])
    x0 = np.sin(theta_rad)
    y0 = np.cos(theta_rad)
    kernel = 0.0
    for y_el in (y0, -y0):                       # element and its partner on the other half of the wire
        r_sq = np.maximum((x_over_a - x0) ** 2 + (y_over_a - y_el) ** 2, 1e-30)
        r_img_sq = (x_over_a + x0 + 2.0 * eta_image) ** 2 + (y_over_a - y_el) ** 2
        kernel = kernel + np.log(r_img_sq / r_sq)
    return np.sum(density * kernel) * dtheta / (2.0 * np.pi)


def wire_plane_potential(x_over_a, y_over_a, eta):
    """
    Exact V_DC(x, y)/V0 of a perfectly conducting wire (radius a, axis at the
    origin) held at V0 in front of a grounded plane x = -eta*a: line charges
    +-lambda at x = -eta +- sqrt(eta^2 - 1), V/V0 = ln(r_-/r_+)/arccosh(eta).
    Equal to 1 on the wire and 0 on the plane.
    """
    h = np.sqrt(eta**2 - 1.0)
    r_plus = np.hypot(np.asarray(x_over_a) + eta - h, y_over_a)
    r_minus = np.hypot(np.asarray(x_over_a) + eta + h, y_over_a)
    return np.log(r_minus / r_plus) / np.arccosh(eta)


# ---------------------------------------------------------------------------
# potential profile and turning point
# ---------------------------------------------------------------------------
def load_potential_profile(path):
    """
    Read x/a, V/V0 (negative, as tabulated) and return x/a, -V/V0 and the cubic
    spline of -V/V0 used by the trajectory scripts.
    """
    x, V = np.loadtxt(path, skiprows=1, delimiter=" ").T
    Vpos = -1 * np.asarray(V)
    return x, Vpos, CubicSpline(x, Vpos)


def gamma_of(beta):
    return 1.0 / np.sqrt(1 - beta * beta)


def C0_of(beta):
    """Prefactor C0 = m c^2 gamma / 2 (eV) of the turning-point condition, SI Eq. (S29)."""
    return me_c2_eV * gamma_of(beta) / 2.0


def V0_theta_curve(beta, V_norm_at_b, b_nm, image_force=False,
                   theta_min_mrad=0.01, theta_max_mrad=2.5, n=1000):
    """
    Gate voltage V0 that places the turning point at b for each incidence angle,
    from SI Eq. (S29), e V0 |V(b)/V0| = (m c^2 gamma/2) beta^2 sin^2(theta) + e^2/(4 gamma b):
        V0 = C0 [beta^2 sin^2(theta) + r_e/(2b)] / (-V(b)/V0)
    with C0 = m c^2 gamma/2 and r_e = 2.818e-6 nm/gamma^2 (image force) or 0.
    Returns V0 (V) and theta (mrad).
    """
    re_nm = 2.818e-6 / gamma_of(beta)**2 if image_force else 0.0
    theta_curve_mrad = np.linspace(theta_min_mrad, theta_max_mrad, n)
    theta_curve_rad = theta_curve_mrad * 1e-3
    term1 = beta**2 * np.sin(theta_curve_rad)**2
    term2 = re_nm / (2 * b_nm)
    V0_curve = C0_of(beta) * (term1 + term2) / V_norm_at_b
    return V0_curve, theta_curve_mrad


def theta_for_V0(V0_curve, theta_curve_mrad, V0_target):
    """Grid point of the V0(theta) curve closest to V0_target: (theta_mrad, V0_actual)."""
    ind = int(np.argmin(np.abs(V0_curve - V0_target)))
    return theta_curve_mrad[ind], V0_curve[ind]


def fig1_angle(beta, b_norm_a, V_interp, a_nm, V0_target):
    """
    Incidence angle of the Fig. 1 trajectory (also used for Fig. S2): grid point closest to
    V0_target of the V0(theta) curve on 1000 angles in [0.05, 4] mrad, stored with 10 decimals
    as in the original single-velocity scripts.  Returns (theta_mrad, V0_actual).
    """
    V0_curve, theta_curve = V0_theta_curve(beta, float(V_interp(1.0 + b_norm_a)), b_norm_a * a_nm,
                                           theta_min_mrad=0.05, theta_max_mrad=4.0, n=1000)
    V0_curve = np.array([float("%.10f" % v) for v in V0_curve])
    return theta_for_V0(V0_curve, theta_curve, V0_target)


def trajectory_xt(beta, theta_mrad, b_norm_a, V_interp, a_nm, x_max_norm_a,
                  image_force=False, nx=2000):
    """
    Bent trajectory for incidence angle theta and turning point b (in units of a):
        (dx/dt)^2 = c^2 F(x),
        F(x) = beta^2 sin^2(theta) [1 - V(x)/V(b)] + (r_e/2a) [a/(x-a) - (V(x)/V(b)) a/b]   (SI Eq. S28)
    with x - a and b measured from the surface.  dt/dx = a/(c sqrt(F)) is singular at the
    turning point (F(b) = 0, F ~ F'(b) (x - b)), so the integral is done with the substitution
        (x - a)/a = b/a + u^2,   t(u) = (a/c) int_0^u 2u' du' / sqrt(F(b/a + u'^2)),
    whose integrand is regular: 2u/sqrt(F) -> 2/sqrt(F'(b)) at u = 0.  The grid is uniform in u
    (nx points), so the electron starts exactly at b at t = 0 and the points are dense near b,
    where it is slowest.  The incoming branch is the mirror image.  Returns t (s) and x/a from
    the wire axis (2 nx - 1 points, t strictly increasing).

    Raises ValueError if F'(b) <= 0 or F < 0 between b and x_max: then the electron cannot turn
    at b (with the image force, this happens when the image attraction at b exceeds the gate force).
    """
    s2 = beta**2 * np.sin(theta_mrad * 1e-3)**2
    re_a = (2.818e-6 / gamma_of(beta)**2 if image_force else 0.0) / a_nm    # r_e/a
    Vb = float(V_interp(b_norm_a + 1.0))
    if hasattr(V_interp, "derivative"):
        dVb = float(V_interp.derivative()(b_norm_a + 1.0))
    else:
        h = 1e-6
        dVb = float(V_interp(b_norm_a + 1.0 + h) - V_interp(b_norm_a + 1.0 - h)) / (2 * h)

    def F_arg(x_norm_a):
        Vratio = V_interp(x_norm_a + 1.0) / Vb
        return s2 * (1.0 - Vratio) + 0.5 * re_a * (1.0 / x_norm_a - Vratio / b_norm_a)

    dF_b = -s2 * dVb / Vb + 0.5 * re_a * (-1.0 / b_norm_a**2 - dVb / (Vb * b_norm_a))   # F'(b), per unit x/a
    u = np.linspace(0.0, np.sqrt(x_max_norm_a - b_norm_a), nx)
    x_grid = b_norm_a + u**2
    F_vals = F_arg(x_grid[1:])
    if dF_b <= 0 or np.any(F_vals <= 0):
        bad = x_grid[1:][F_vals <= 0]
        raise ValueError(
            f"no turning point at b/a = {b_norm_a:g} for v/c = {beta:.3f}, theta = {theta_mrad:.4f} mrad"
            f"{' (image force)' if image_force else ''}: F'(b) = {dF_b:.3e}"
            + (f", F < 0 for (x - a)/a in [{bad.min():.4f}, {bad.max():.4f}]" if bad.size else ""))
    g = np.empty(nx)
    g[0] = 2.0 / np.sqrt(dF_b)
    g[1:] = 2.0 * u[1:] / np.sqrt(F_vals)
    t_vals = cumulative_trapezoid(g, u, initial=0.0) * (a_nm * 1e-3) / c
    t_full = np.concatenate([-t_vals[:0:-1], t_vals])
    x_full = np.concatenate([x_grid[:0:-1], x_grid]) + 1
    return t_full, x_full
