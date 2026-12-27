# Data

Plain-text tables (`np.loadtxt`), one per plotted quantity. Header lines start with `#`.
The scripts that generate them are described in [`../simulations/README.md`](../simulations/README.md).

Common parameters: wire radius a = 200 nm, ε = 12.25 + i Im ε, observation plane
z_obs = 2 µm, turning point b = 0.1 a = 20 nm, gate at d/a = 1 with V0 = 0.2 V/β² (0.408 V at
v/c = 0.7), Im ε = 1e-5 unless stated otherwise.

## `inputs/`: inputs shared by several figures

| File | Content | Columns | Made by |
|---|---|---|---|
| `potential_profile.txt` | DC potential on the electron side of the wire, y = 0, d/a = 1, x/a = 1…61 (7201 points: step 0.002 up to x/a = 4, then 0.01); every trajectory uses it. Stored as −V/V0 (−1 on the wire) | x/a, V/V0 | `simulations/dc_potential/potential_profile.py` |
| `trajectory_Fig1_beta0.700_theta1.493mrad.txt` | bent trajectory of Figs. 1 and S2 (v/c = 0.7, θ = 1.4932 mrad, V0 = 0.408 V), 3999 points up to x/a = 61 | t (s), x/a (from the wire axis) | `figures/Fig1.py --recompute` (same algorithm as the velocity scans, with the θ grid [0.05, 4] mrad) |
| `theta_vs_velocity.txt` | incidence angle that gives the turning point b = 20 nm at V0 = 0.2 V/β², v/c = 0.600…0.950 (351 values) | v/c, E_e (keV), θ (mrad), V0 used (V) | `simulations/trajectories_vs_velocity.py` |
| `theta_vs_velocity_image_force.txt` | same, with the image potential (angles 1.2–2.1 % smaller than without it) | same | `… --image-force` |
| `dispersion_TM0_ImEps{1e-05,1e-04,1e-03,3e-03,5e-03}.txt` | lowest TM (m = 0) band on 8000 values of Re(qa) in [0.8, 3.2] | Re(qa), Im(qa), ħω (eV), \|residual\| | `simulations/dispersion_vs_velocity.py` |
| `intersections_ImEps{…}.txt` | crossing of that band with ω = qv for each v/c | v/c, ħω_WG (eV), Re(q_WG a), Im(q_WG a), L_p (µm) | `simulations/dispersion_vs_velocity.py` |

## Per-figure tables

| File | Figure | Content | Columns |
|---|---|---|---|
| `Fig1b_dispersion.txt` | 1(b) | TM (m = 0) band for Im ε = 1e-4 (410 points, Re(qa) from 4 down to the light line) | Re(qa), Im(qa), ħω (eV), \|residual\| |
| `Fig1d_spectrum.txt` | 1(d), 1(e) | mode-pole field spectrum at r_obs = (a, 0, 2 µm), 2000 energies in ħω_WG ± 10 meV, bent trajectory of Fig. 1, converged τ window ±9.0 ps, step 0.6 fs | ħω (eV), Re E_R, Im E_R, Re E_z, Im E_z (V s/m) |
| `Fig2_ImEps{1e-05,1e-04,1e-03,3e-03,5e-03}.txt` | 2(a), 2(b), S4 (solid) | Lorentzian fit vs velocity at R_obs = 1.001 a | v/c, peak \|E\|² ((V s/m)²), ħω_WG (eV), w = ħγ_f/2 (eV, **half** width), τ window T (ps) |
| `FigS4_image_force_ImEps{1e-05,1e-04,1e-03,3e-03}.txt` | S4 (dashed) | same with the image force, also at R_obs = 1.001 a | same |
| `Fig3a_bp{1,10,20}nm.txt` | 3(a) | absorber on resonance at b_p = 1, 10, 20 nm | see below |
| `Fig3b_delta{0,1e-3,2e-3}.txt` | 3(b) | b_p = 20 nm, ω_p/ω_WG = 1, 0.999, 0.998 | see below |
| `FigS2_m{0,1,2,3}.txt` | S2 | full-numerics field of the order +m alone (−m has the same intensity), 500 energies in the window of m = 0 (ħω_WG ± 10 meV), r_obs = (a, 0, 2 µm), τ window ±13.5 ps | ħω (eV), Re/Im E_R, Re/Im E_φ, Re/Im E_z (V s/m) |
| `FigS5a_mean_density.txt` | S5(a) | mean surface charge vs gap, σ0 = V0/(8πa) | d/a, ⟨\|σ\|⟩/σ0 (BEM, N = 200; dashed), 2/ln(2 + 2d/a) (solid) |
| `FigS5b_density_vs_angle.txt` | S5(b) | surface charge around the wire for d/a = 1 (BEM, N = 200) | φ (deg; 180° faces the gate), \|σ\|/σ0 |
| `FigS5c_d{1,5,20}a.txt` | S5(c) | DC potential along y = 0, exact cylinder–plane solution (−1 on the wire, 0 on the gate) | x/a, V/V0 |

Columns of the Fig. 3 tables (Gaussian units):

1. v/c
2. A, the Lorentzian weight of |E|² in Eq. (2), in (statV s/cm)² × eV (the fit is done in ħω)
3. ħω_WG (eV)
4. ħγ_f, the **full** width (eV)
5. N_WG numerical, Eq. (3)
6. N_WG analytical, Eq. (4)
7. N_0 numerical (direct field of a straight electron at R = a_p)
8. N_0 analytical, 2α c a_p ω_p / v²
9. τ window T (ps)

N_WG and N_0 count the photons absorbed by a particle with radiative reaction (non-radiative width
γ_p = γ_f, radiative width γ_rad = (2/3)(ω_p a_p/c)³ω_p), so column 8 also carries the absorbed fraction
γ_p/(γ_p + γ_rad).

The plotted enhancement is column 5 / column 7 (solid) and column 6 / column 8 (dashed).

## Units and conventions

- Fields in SI tables are the Fourier components E(ω) = ∫dt e^{iωt} E(t), in V s/m. Fig. 1(d)
  plots |E|² (a ω_WG)², in V².
- The Fig. 3 tables are in Gaussian units (statV, cm, s), as in the original absorption code.
- ħ = 6.58211899e-16 eV s and c = 2.99792458e14 µm/s (`src/constants.py`).
- The width in the Fig. 2 and S4 tables is the half width w (γ_f = 2w/ħ). In the Fig. 3
  tables it is the full width ħγ_f. The two scripts use different fit windows and
  observation points, so the values do not coincide.
