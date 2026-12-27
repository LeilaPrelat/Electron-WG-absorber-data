# Simulations

These scripts regenerate every table in `data/`. The figure scripts in `figures/` read
`data/` and do not need them. Run everything from the repository root. Outputs go to
`simulations/output/`, which git ignores. Use `--check` to compare an output with the
stored table.

| Step | Script | Produces | Runtime | Verified against `data/` |
|---|---|---|---|---|
| 0 | `dc_potential/potential_profile.py` | `potential_profile.txt` (DC potential used by all trajectories) | 1 s (+ g++ build of `b.cpp`) | identical; 2×10⁻⁶ from the exact wire–plane potential |
| 1 | `dispersion_vs_velocity.py` | `dispersion/dispersion_TM0_ImEps*.txt`, `dispersion/intersections_ImEps*.txt` (Fig. S3; inputs of Figs. 2, 3, S4) | 3 s per Im ε | dispersion ≤ 2e-13 (last digit), intersections identical, all 5 Im ε |
| 2 | `trajectories_vs_velocity.py [--image-force]` | `trajectories[_image_force]/theta_vs_velocity.txt` + 351 trajectories (50 MB each set) | 3 s | θ tables identical |
| 3 | `field_fits_vs_velocity.py [--image-force]` | `field_fits/field_fit_ImEps*_Robs*.txt` (Fig. 2, Fig. S4) | 5–50 s per velocity (∝ τ window); ~30 min per Im ε with 4 workers | identical |
| 4 | `absorption_vs_velocity.py --panel a / b` | `absorption/Fig3a_*.txt`, `absorption/Fig3b_*.txt` (Fig. 3), plus `*_noradiation.txt` without radiative damping (same field spectra) | 20–270 s per velocity; ~2 h per curve with 4 workers | identical |
| – | `higher_orders/` (see below) | Fig. S2 spectra | 1 min + ~5 min | identical |

Use `--stride n` on steps 3 and 4 to run every n-th velocity only, for a quick test with `--check`.
Steps 3 and 4 run the velocities in parallel, single-threaded processes (`src/parallel.py`). The
default, `--workers` = ⌈0.6 n_cores⌉ − 1 (4 on 8 cores), keeps the load below 60 %; run them
with `nice` to leave the machine responsive. `rerun_option_A.sh` runs all the steps in order (about 16 h
with 4 workers). "Identical" in the last column means that the output has the same numbers as the table in `data/`.

## Shared code (`../src/`)

| Module | Content |
|---|---|
| `constants.py` | ħ, c, α, m_e c² (same values as the original `global_constants.py`) |
| `waveguide.py` | TM (m = 0) secular equation, branch tracing, crossing with the electron line, mode pole q_WG(ω) and residue of the reflection coefficient (mode-pole approximation) |
| `ppa_field.py` | Induced field of a bent trajectory in the mode-pole approximation (+q pole for τ < z/v, −q pole for τ > z/v, Eq. (1) of the paper and Sec. S3 of the SI), τ grids, Lorentzian models, Tukey window and FFT to the time domain |
| `trajectory.py` | compiles and runs the BEM solver, potential of the BEM charge, turning-point relation V0(θ), trajectory x(t) from SI Eq. (S29) |
| `absorber.py` | small-particle polarizability, Eq. (3) integrand, Eq. (4), direct-excitation N_0 |
| `plotstyle.py` | sizes, fonts, ticks, smoothing and save helpers shared by the figure scripts |

The numerical functions are copied from the original scripts. Only the global variables
became arguments and the file I/O was removed, so the numbers are the same (see the
"Verified" column).

## Step 0: DC potential (`dc_potential/`)

`b.cpp` (with `jga.h`, `qfint.h`, `rmatrix.h`) is the 2D boundary-element solver for the
surface charge of a wire held at V0 in front of a grounded plane, with the image of each
boundary element mirrored across the gate:

    ./b.out eta N      # eta = D/a = 1 + d/a (D: axis-to-gate distance), N boundary elements

It prints the angle θ (deg) and the charge density n(θ) on half of the wire, with
σ/σ0 = 4n for σ0 = V0/8πa. `src/trajectory.py` compiles it on first use into
`dc_potential/build/b.out` (`g++ -O2`). It reproduces the exact wire–plane solution:
⟨n⟩ = 1/(2 arccosh η) to 10⁻⁶ and the charge contrast (η + 1)/(η − 1) for η = 1.1–101.

`potential_profile.py` builds `data/inputs/potential_profile.txt` for the geometry of the
paper (d/a = 1, η = 2) from the BEM charge and its mirror image, normalized analytically
(V = V0 on the wire), for x/a = 1…61. It prints the difference with the exact potential.

## Steps 1–4: velocity scans (Figs. 2, 3, S3, S4)

The scans use v/c = 0.600, 0.601, …, 0.950 (351 values), a = 200 nm, ε = 12.25 + i Im ε,
z_obs = 2 µm, b/a = 0.1 and V0 = 0.2 V/β². The τ window is chosen for each
velocity by `ppa_field.converged_tau_window`: K0(Δ x_e) must fall to 10⁻⁵ of its value at the
turning point, which gives T = 5.8 ps at v/c = 0.6, 9 ps at 0.7 and 55 ps at 0.95, with a τ
step of 0.6 fs. The window is written as the last
column of the step 3 and 4 tables.

```bash
python simulations/dispersion_vs_velocity.py --check
python simulations/trajectories_vs_velocity.py --check
python simulations/trajectories_vs_velocity.py --image-force --check
python simulations/field_fits_vs_velocity.py --im-eps 1e-5 1e-4 1e-3 3e-3 5e-3 --check          # Fig. 2
python simulations/field_fits_vs_velocity.py --image-force --im-eps 1e-5 1e-4 1e-3 3e-3 --check   # Fig. S4
python simulations/absorption_vs_velocity.py --panel a --check                                  # Fig. 3(a)
python simulations/absorption_vs_velocity.py --panel b --check                                  # Fig. 3(b)
```

Step 3 fits `A/(1 + ((E − E_WG)/w)²)` to |E|² on 500 energies in ħω_WG ± 3 meV. The peak A
and the centre E_WG are fixed, and only w is fitted.

Step 4 fits the area-normalized Lorentzian of Eq. (2) on ħω_WG ± 3 meV (± 3.5 meV for the
detuning scan) to obtain A and γ_f. Then it integrates Eq. (3) for N_WG and computes
Eq. (4), with γ_p = γ_f, a_p = 20 nm, z_p = 2 µm and R_obs = a + b_p. Finally it computes
the direct-excitation reference N_0 at R = a_p. The particle includes radiative
reaction, α_rad = 1/(1/α − 2ik³/3), and γ_p = γ_f is its non-radiative width; only the absorbed
part of the extinction is counted (`--no-radiation` omits the radiative reaction). Eq. (3) is
integrated on an energy grid concentrated at both resonances (800 points each, E = E_c + w sinh u),
which agrees with a uniform 5000-point grid to ≤ 4×10⁻⁵.

Figs. 2 and S4 use the default observation point, R_obs = 1.001 a (`--r-obs`).

## Higher azimuthal orders (`higher_orders/`, Fig. S2)

Field of the orders m = 0–3 for the electron of Fig. 1. The driver, `spectra_m_orders.py`, reads the
Fig. 1 trajectory from `data/inputs/` (written by `figures/Fig1.py --recompute`) and uses a converged τ
window, set by the lowest phase-matching energy of the orders (0.627 eV, m = 1; T = 13.5 ps). Each
m > 0 table is the order +m alone (`sum_pm_m = False`); `sum_pm_m = True` gives the coherent sum of +m and
−m. `global_constants.py` is a small shim that loads `src/constants.py`.

| Script | Does | Output (in `higher_orders/`) |
|---|---|---|
| `hybrid_modes_m_ge1_energy_qR_det_fresnel.py` | hybrid-mode dispersion (det M_qm = 0, SI Eq. (S22b)) and 4×4 Fresnel coefficients for m = 1–3 | `hybrid_modes_m*_energy_qa_*.txt` (+ Fresnel tables and check plots, git-ignored) |
| `PPA_poles_residues_hybrid_m.py` | complex poles and residues of r_qmpp, r_qmsp for m = 0–3 | `PPA_poles_residues_m*_*.txt` |
| `spectra_m_orders.py` | field spectra per order: mode-pole approximation and full numerics (pole terms + non-pole remainder), all orders in the window of m = 0 | `../output/higher_orders/E_spectrum_*` (the `*_window_m0_*` files and m = 0 are `data/FigS2_m*.txt`) |
| `electric_field_PPA_aux_m.py`, `E_temporal_field_with_PPA_medium2_m.py` | modules used by the scripts above | – |

```bash
python simulations/higher_orders/hybrid_modes_m_ge1_energy_qR_det_fresnel.py   # together with the next one ~50 s
python simulations/higher_orders/PPA_poles_residues_hybrid_m.py
python simulations/higher_orders/spectra_m_orders.py                           # ~5 min
```

The first two regenerate the tables shipped in this folder bit for bit (tested in a copy).
The third writes the tables `data/FigS2_m*.txt`.
