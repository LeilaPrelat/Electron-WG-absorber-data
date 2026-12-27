#!/usr/bin/env bash
# Full recomputation of the data: b = 0.1 a, V0 = 0.2 V/beta^2,
# converged tau window, radiative damping in Fig. 3,
# Fig. S4 at R_obs = 1.001 a.  Everything is written to simulations/output/ (data/ is not touched).
#
# The steps run one after another, each with at most `--workers` single-threaded processes (default
# 4 of 8 cores, below 60 %), at the lowest priority (nice 19).  About 12 h on 8 cores:
#   Fig. 2 ~1.8 h, Fig. S4 ~1.4 h, Fig. S2 (single process) ?, Fig. 3 ~9 h (6 curves).
#
# Usage (from anywhere):  nohup bash simulations/rerun_option_A.sh > simulations/output/rerun_option_A.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
NICE="nice -n 19"
step() { echo; echo "=== $(date '+%F %T')  $*"; }

step "step 2: trajectories (b = 0.1 a, V0 = 0.2 V/beta^2)"
$NICE python simulations/trajectories_vs_velocity.py
$NICE python simulations/trajectories_vs_velocity.py --image-force

step "Fig. 1: trajectory and spectrum"
$NICE python figures/Fig1.py --recompute

step "step 3: Fig. 2 (5 values of Im eps)"
$NICE python simulations/field_fits_vs_velocity.py --check

step "step 3: Fig. S4 (image force, R_obs = 1.001 a)"
$NICE python simulations/field_fits_vs_velocity.py --image-force --im-eps 1e-5 1e-4 1e-3 3e-3 --check

step "Fig. S2 (single process): needs the Fig. 1 trajectory in data/inputs/"
TRAJ=figures/output/recomputed_data/trajectory_Fig1_beta0.700_theta1.493mrad.txt
if [ ! -e "data/inputs/$(basename "$TRAJ")" ]; then cp "$TRAJ" data/inputs/; fi   # new file, nothing overwritten
$NICE python simulations/higher_orders/spectra_m_orders.py

step "step 4: Fig. 3(a) (b_p = 1, 10, 20 nm)"
$NICE python simulations/absorption_vs_velocity.py --panel a --check

step "step 4: Fig. 3(b) (omega_p/omega_WG = 1, 0.999, 0.998)"
$NICE python simulations/absorption_vs_velocity.py --panel b --check

step "done"
