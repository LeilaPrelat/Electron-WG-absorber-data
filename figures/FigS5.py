#!/usr/bin/env python3
"""
Fig. S5: surface charge and voltage of a wire at -V0 in front of a grounded planar gate (SM Sec. S6).

(a) mean charge <|sigma|>/sigma_0 versus d/a: boundary-element solver b.cpp (dashed) and the d >> a limit
    2/log(2 + 2 d/a) (solid), as in the SM caption; green dot: d/a = 1.
(b) |sigma(phi)|/sigma_0 for d/a = 1 (phi = 180 deg faces the gate).
(c) V^DC(x, 0)/V0 for d/a = 1, 5, 20: exact cylinder-plane solution, -1 on the wire and 0 on the gate.

Usage: python figures/FigS5.py [--panels a b c] [--elements 200] [--source other.cpp]
Output: figures/output/FigS5a.pdf, FigS5b.pdf, FigS5c.pdf, assembled by hand; needs g++
        figures/output/recomputed_data/FigS5*.txt, the plotted values (the tables of data/, with which they are compared)
"""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plotstyle as ps  # noqa: E402

BEM = ROOT / "simulations" / "dc_potential"
BOX = (216.4, 184.3)                      # axes box of each panel (pt)
ST = ps.Scaled(BOX[1] / (0.77 * 3 * 72))  # uniform fonts: text 14.4 pt, math 18 pt
plt.rcParams.update({"mathtext.fontset": "cm", "font.size": ST.font})

def run_bem(executable, gap, elements):
    """Return the solver angle in degrees and the charge magnitude in units of sigma_0."""
    result = subprocess.run(
        [str(executable), str(1 + gap), str(elements)],
        check=True,
        capture_output=True,
        text=True,
    )
    theta, density = np.loadtxt(result.stdout.splitlines()).T
    return theta, np.abs(4 * density)


def new_axes(n):
    """Figure with n axes boxes of BOX pt in a row."""
    left, step, bottom = 75, BOX[0] + 90, 62
    W, H = left + step * n, bottom + BOX[1] + 30
    fig = plt.figure(figsize=(W / 72, H / 72))
    return fig, [fig.add_axes([(left + i * step) / W, bottom / H, BOX[0] / W, BOX[1] / H]) for i in range(n)]


def compile_solver(source, build_dir):
    executable = Path(build_dir) / (source.stem + ".out")
    subprocess.run(["g++", "-O2", "-w", str(source), "-o", str(executable)], check=True)
    return executable


def add_geometry(ax):
    inset = ax.inset_axes([0.04, 0.31, 0.49, 0.62])
    inset.set(xlim=(0, 4.4), ylim=(0, 4.8), aspect="equal")
    inset.axis("off")
    inset.add_patch(Rectangle((0.15, 0.4), 0.55, 3.8, fc="0.65", ec="black", lw=0.6))
    inset.add_patch(Circle((2.7, 2.3), 1, fc="0.6", ec="black", lw=0.6))
    inset.text(0.42, 4.35, "Gate", ha="center")
    inset.text(2.7, 2.3, r"$\epsilon$", ha="center", va="center", fontsize=ST.math)
    inset.scatter([1.7, 3.7], [2.3, 2.3], color=["cyan", "darkviolet"], s=20, zorder=3)
    inset.annotate("", (1.7, 1.5), (0.7, 1.5), arrowprops={"arrowstyle": "<->"})
    inset.text(1.2, 1.43, r"$d$", ha="center", va="top", fontsize=ST.math)
    inset.annotate("", (1.45, 3.3), (1.45, 2.3), arrowprops={"arrowstyle": "<->"})
    inset.text(1.22, 2.8, r"$a$", ha="right", va="center", fontsize=ST.math)

    angle = ax.inset_axes([0.68, 0.05, 0.28, 0.34])
    angle.set(xlim=(0, 1.2), ylim=(0, 1.2), aspect="equal")
    angle.axis("off")
    origin = (0.1, 0.1)
    angle.annotate("", (1.12, 0.1), origin, arrowprops={"arrowstyle": "->"})
    angle.annotate("", (0.1, 1.12), origin, arrowprops={"arrowstyle": "->"})
    angle.plot([0.1, 0.71], [0.1, 0.96], "k--", lw=1.1)
    angle.add_patch(Arc(origin, 0.46, 0.46, theta1=0, theta2=54, lw=0.9))
    angle.text(0.42, 0.27, r"$\varphi$", fontsize=ST.math)
    angle.text(1.04, 0.15, r"$\hat{x}$", fontsize=ST.math)
    angle.text(0.17, 1.04, r"$\hat{y}$", fontsize=ST.math)


def make_panels(executable, elements):
    """The three panels as separate figures, {letter: figure}, and the plotted values, {file: (columns, header)}."""
    tables = {}
    figs, axes = zip(*(new_axes(1) for _ in "abc"))
    (ax_avg,), (ax_angle,), (ax_v,) = axes
    gaps = np.geomspace(0.5, 100, 100)
    average = [run_bem(executable, gap, elements)[1].mean() for gap in gaps]
    theta, angular = run_bem(executable, 1.0, elements)
    ax_avg.plot(gaps, average, "--", color="red", lw=1.6)
    ax_avg.plot(gaps, 2 / np.log(2 * (1 + gaps)), "-", color="red", lw=1.6)
    ax_avg.scatter(1, angular.mean(), color="green", s=20, zorder=3)
    ax_avg.set(xscale="log", xticks=[1, 10, 100], xticklabels=["10⁰", "10¹", "10²"])
    exact = 2 / np.arccosh(1 + gaps)
    print(f"(a) max relative difference with the exact 2/arccosh(1 + d/a): {np.max(np.abs(average / exact - 1)):.1e}; "
          f"d/a = 1: {angular.mean():.4f} (exact {2 / np.arccosh(2):.4f}, limit {2 / np.log(4):.4f})")
    tables["FigS5a_mean_density.txt"] = (
        [gaps, average, 2 / np.log(2 * (1 + gaps))],
        f"d/a   <|sigma|>/sigma0 (BEM, N = {elements}; dashed)   2/ln(2 + 2 d/a) (solid);   sigma0 = V0/(8 pi a)")

    # The solver uses x/a = sin(theta), whereas the figure uses x/a = cos(phi).
    # PEC symmetry gives zero angular derivative at both endpoints, so extend
    # the two closest midpoint values to 0 and 180 degrees for the markers.
    phi = 90 - theta[::-1]
    angular = angular[::-1]
    phi_plot, sigma_plot = np.r_[0, phi, 180], np.r_[angular[0], angular, angular[-1]]
    ax_angle.plot(phi_plot, sigma_plot, color="green", lw=1.6)
    tables["FigS5b_density_vs_angle.txt"] = (
        [phi_plot, sigma_plot],
        f"phi (deg; 180 faces the gate)   |sigma(phi)|/sigma0 (BEM, N = {elements}, d/a = 1);   sigma0 = V0/(8 pi a)")
    ax_angle.scatter([0, 180], angular[[0, -1]], color=["darkviolet", "cyan"], s=20, zorder=3)
    ax_angle.set(xticks=[0, 45, 90, 135, 180])
    print(f"(b) d/a = 1: {angular[0]:.4f} at phi = 0, {angular[-1]:.4f} at 180 deg, ratio {angular[-1] / angular[0]:.3f} (exact 3)")
    add_geometry(ax_angle)

    x = np.linspace(1, 1.5, 301)
    for gap in (1, 5, 20):
        eta = 1 + gap
        offset = np.sqrt(eta**2 - 1)
        voltage = -np.log((x + eta + offset) / (x + eta - offset)) / np.arccosh(eta)
        ax_v.plot(x, voltage, lw=1.6, label=fr"$d/a={gap}$")
        tables[f"FigS5c_d{gap}a.txt"] = (
            [x, voltage], f"x/a   V_DC(x,0)/V0 (exact, d/a = {gap}; -1 on the wire, 0 on the gate)")
    ax_v.legend(loc="upper left", frameon=False, fontsize=ST.math, handletextpad=0.3, handlelength=1,
                labelspacing=0.1, borderaxespad=0.3)

    labels = ((["Gate-surface distance", "$d/a$"], [r"$\langle |\sigma|\rangle/\sigma_0$"]),
              (["Angle", r"$\varphi$", "(degrees)"], [r"$|\sigma(\varphi)|/\sigma_0$"]),
              (["$x/a$"], [r"$V^{\rm DC}(x,0)/V_0$"]))
    for fig, ax, (xlabel, ylabel) in zip(figs, (ax_avg, ax_angle, ax_v), labels):
        ST.ticks(ax)
        ST.label(fig, ax, xlabel, "bottom")
        ST.label(fig, ax, ylabel, "left")
    return dict(zip("abc", figs)), tables


def save_tables(tables, folder):
    """Write the plotted values and print their largest difference with the tables of data/."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (columns, header) in tables.items():
        values = np.column_stack(columns)
        np.savetxt(folder / name, values, header=header)
        ref = np.loadtxt(ps.DATA / name) if (ps.DATA / name).exists() else np.empty(0)
        print(f"  wrote {folder / name}; max difference with data/: "
              + (f"{np.max(np.abs(values - ref)):.1e}" if ref.shape == values.shape else "different points"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=BEM / "b.cpp", help="C++ BEM source")
    parser.add_argument("--elements", type=int, default=200, help="BEM elements per half-wire")
    parser.add_argument("--panels", nargs="+", choices=list("abc"), default=list("abc"), help="panels to save")
    args = parser.parse_args()
    if args.elements < 2:
        parser.error("--elements must be at least 2")
    source = args.source.resolve()
    if not source.is_file():
        parser.error(f"solver source not found: {source}")

    with TemporaryDirectory() as build_dir:
        executable = compile_solver(source, build_dir)
        figs, tables = make_panels(executable, args.elements)
        save_tables(tables, ps.OUT / "recomputed_data")
        for letter in args.panels:
            ps.save(figs[letter], f"FigS5{letter}")


if __name__ == "__main__":
    main()
