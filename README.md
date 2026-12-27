# Waveguide-mediated enhancement of free-electron coupling to nanoscale absorbers: code and data

Code and data behind the figures of

> L. Prelat and F. J. García de Abajo,
> *Waveguide-Mediated Enhancement of Free-Electron Coupling to Nanoscale Absorbers*,
> Phys. Rev. Lett. (accepted), https://doi.org/10.1103/33xl-th1z.

Free electrons couple weakly to narrow resonances in nanoscale absorbers, because their near field is
broadband and short-range. The paper shows theoretically that a silicon waveguide can collect the field of an
electron bent toward it by electrostatic gating and turn it into a spectrally narrow guided wave packet.
This packet excites a small particle placed beside the waveguide and raises the number of absorbed photons
by up to ~10³ compared with direct electron excitation.

## Quick start

```bash
pip install -r requirements.txt      # numpy (< 2), scipy, matplotlib
python figures/Fig1.py               # any figure script

for f in Fig1 Fig2 Fig3 FigS2 FigS3 FigS4 FigS5; do python figures/$f.py; done    # all figures, ~40 s
```

The scripts plot from the tables in `data/` and write PDF and PNG files to `figures/output/`. They also print
the numbers quoted in the paper. `FigS5.py` compiles a small C++ program and needs `g++`.
Tested with Python 3.11.5, numpy 1.24.3, scipy 1.11.3 and matplotlib 3.8.0.

## Figure → script → data

"S" figures are those of the Supplemental Material (SM).

| Figure | Script | Data read (`data/`) | Recomputing the data |
|---|---|---|---|
| 1 b–e: dispersion, turning point, field spectrum, wave packet | `figures/Fig1.py` | `Fig1b_dispersion.txt`, `Fig1d_spectrum.txt`, `inputs/potential_profile.txt` | `--recompute` (~30 s) |
| 2 a,b: linewidth and spectral weight vs velocity | `figures/Fig2.py` (panel b: `Fig2b_spectral_weight.pdf`) | `Fig2_ImEps*.txt`, `inputs/theta_vs_velocity.txt` | `simulations/`, steps 1–3 (~2.4 h) |
| 3 a,b: enhancement factor vs velocity | `figures/Fig3.py` | `Fig3a_bp*nm.txt`, `Fig3b_delta*.txt`, `inputs/theta_vs_velocity.txt` | `simulations/`, step 4 (~12 h) |
| S2: higher azimuthal orders | `figures/FigS2.py` | `FigS2_m{0..3}.txt` | `simulations/higher_orders/` (~5 min) |
| S3 a,b: phase matching | `figures/FigS3.py` | `inputs/intersections_ImEps1e-05.txt` | `--recompute` (3 s) |
| S4 a,b: effect of the image force | `figures/FigS4.py` | `Fig2_ImEps*.txt`, `FigS4_image_force_ImEps*.txt` | `simulations/`, steps 2–3 (~2 h) |
| S5 a–c: surface charge and potential of the gated wire | `figures/FigS5.py` | `FigS5*.txt` (comparison) | at every run (~30 s) |

Figs. 1(a) and S1 are schematics. The assembled figures, with panel letters, schematics and insets, are the
Inkscape files in `figures/output/final_figures/`.

## Repository layout

```
paper/submission-2026-xii-18/   paper.tex, SM.tex and their PDFs
data/                one text table per plotted quantity; columns and units in data/README.md
  inputs/              inputs shared by several figures: DC potential, trajectory, angles, dispersion
src/                 shared physics code
  constants.py         ħ, c, α, m_e c²
  waveguide.py         TM (m = 0) guided mode: dispersion, phase matching, pole and residue
  trajectory.py        DC potential of the gated wire, turning point, bent trajectory
  ppa_field.py         field induced by a bent electron in the mode-pole approximation
  absorber.py          particle polarizability, absorbed photons N_WG (Eqs. 3, 4) and N_0
  parallel.py          parallel velocity scans
  plotstyle.py         sizes, fonts and save helpers of the figures
figures/             one script per figure
  output/              the resulting panels (PDF and PNG)
    final_figures/       the assembled figures of the paper and SM (SVG and PDF)
simulations/         calculations that generate data/; steps and run times in simulations/README.md
  dc_potential/        boundary-element solver of the gated wire (C++) and potential profile
  higher_orders/       azimuthal orders m = 0–3 (Fig. S2)
  *_vs_velocity.py     dispersion, trajectories, field fits and absorption for v/c = 0.6–0.95
  rerun_option_A.sh    runs all the steps (~16 h with 4 processes)
```

## Physical conventions

* Silicon wire of radius a = 200 nm in vacuum, ε = 12.25 + i Im ε with Im ε = 10⁻⁵ unless stated otherwise.
  Only the lowest TM band (m = 0) is used in the main text.
* The electron moves along z and is bent in the x–z plane. Its turning point is at b = 0.1 a = 20 nm from the
  surface. The grounded gate is at d = a from the surface and the wire is at −V0, with V0 = 0.2 V/β²
  (β = v/c; 0.41 V at v/c = 0.7).
* x is measured from the wire axis, so x = a is the surface. The incidence angle θ is measured from the
  waveguide axis.
* The field is evaluated at z = 2 µm from the turning point, at R = a (Fig. 1), 1.001 a (Figs. 2, S4) or a + b_p (Fig. 3).
* The particle has a_p = 20 nm, the nonradiative linewidth γ_p = γ_f, and radiative reaction.
* Energies are in eV. Fields are Fourier amplitudes E(ω) in V s/m, except in the Fig. 3 tables (Gaussian units).

## What is not in the repository

The raw outputs of the simulations (`simulations/output/`, ~200 MB, mostly electron trajectories) are not
versioned. The tables derived from them are in `data/`, and `simulations/README.md` explains how to regenerate them.

## Citation

If you use this code or data, please cite

```bibtex
@article{Prelat_waveguide_mediated_enhancement,
  author  = {Prelat, L. and Garc{\'\i}a de Abajo, F. J.},
  title   = {Waveguide-Mediated Enhancement of Free-Electron Coupling to Nanoscale Absorbers},
  journal = {Phys. Rev. Lett.},
  year    = {2026},
  note    = {accepted},
  doi     = {10.1103/33xl-th1z}
}
```

(see also `CITATION.cff`). Volume and article number will be added once the paper is published.

## License

The code and data in this repository are released under the MIT License, see `LICENSE`.
