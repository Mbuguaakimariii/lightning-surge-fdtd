"""
Runs the lightning surge studies and writes the figures.

    python run_studies.py                       # everything, dx = 5 m
    python run_studies.py --fast                # dx = 10 m, fewer sweep points
    python run_studies.py --only arrester sweeps
    python run_studies.py --animate             # also writes a GIF

Needs numpy and matplotlib (Pillow as well for --animate).
"""
from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np

from surge_fdtd import (Arrester, Line, Source, lattice_load_voltage, rms_error,
                        simulate)

US = 1e6  # s -> us
KV = 1e-3  # V -> kV
XLAB_T = r"time ($\mu$s)"


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"   saved {path}")


def lattice_error(res, line, src, r_load):
    return rms_error(res.v["load"], lattice_load_voltage(res.t, line, src, r_load))


# ---------------------------------------------------------------------------
def study_validation(line, dx, outdir, fast=False):
    print("\n[1] Validation against the lattice diagram (Rs = 100 ohm, lossless)")
    src = Source(r_s=100.0)
    cases = [("Open circuit", np.inf), ("Rl = 1600 ohm", 1600.0),
             ("Rl = 100 ohm", 100.0), ("Matched, Rl = Z0", line.z0)]

    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (label, rl) in zip(axs.ravel(), cases):
        res = simulate(line, src, rl, dx=dx, t_end=150e-6)
        ana = lattice_load_voltage(res.t, line, src, rl)
        err = rms_error(res.v["load"], ana)
        print(f"   {label:<17s} peak FDTD {res.peak() * KV:8.1f} kV | "
              f"analytic {ana.max() * KV:8.1f} kV | RMS error {100 * err:.4f} %")
        ax.plot(res.t * US, ana * KV, "k", lw=2.5, alpha=0.35, label="analytical (lattice)")
        ax.plot(res.t * US, res.v["load"] * KV, "r--", lw=1.3, label="FDTD")
        ax.set_title(f"{label}  (RMS error {100 * err:.3f} %)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel(XLAB_T)
    for ax in axs[:, 0]:
        ax.set_ylabel("voltage at far end (kV)")
    fig.suptitle("FDTD vs analytical bounce-diagram solution")
    save(fig, outdir, "fig1_validation.png")


def study_bounce(line, dx, outdir, fast=False):
    print("\n[2] Space-time map, open end, Rs = 100 ohm")
    res = simulate(line, Source(r_s=100.0), np.inf, dx=dx, t_end=100e-6, snap_every=10)
    vmax = np.abs(res.snap_v).max() * KV

    fig, ax = plt.subplots(figsize=(8, 5))
    mesh = ax.pcolormesh(res.x / 1e3, res.snap_t * US, res.snap_v * KV,
                         cmap="RdBu_r", shading="auto", vmin=-vmax, vmax=vmax)
    fig.colorbar(mesh, label="voltage (kV)")
    ax.set_xlabel("distance along line (km)")
    ax.set_ylabel(XLAB_T)
    ax.set_title("Surge bouncing between the source (x = 0) and the open end")
    save(fig, outdir, "fig2_bounce_diagram.png")


def study_arrester(line, dx, outdir, fast=False, insulation=750e3):
    print("\n[3] Surge arrester (Rs = Z0, open-ended line)")
    src = Source(r_s=line.z0)
    runs = [("No arrester", None),
            ("Arrester at the far end", Arrester(position=1.0)),
            ("Arrester at mid-line", Arrester(position=0.5))]

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for label, arr in runs:
        res = simulate(line, src, np.inf, arrester=arr, dx=dx, t_end=100e-6)
        peak = res.peak()
        line_txt = f"   {label:<24s} peak at far end {peak * KV:7.1f} kV"
        axs[0].plot(res.t * US, res.v["load"] * KV, label=f"{label} (peak {peak * KV:.0f} kV)")
        if arr is not None:
            kj = res.arrester_energy / 1e3
            line_txt += (f" | energy {kj:6.2f} kJ"
                         f" | peak current {res.arrester_current.max() / 1e3:.2f} kA")
            axs[1].plot(res.t * US, res.arrester_current / 1e3, label=f"{label} ({kj:.1f} kJ)")
        print(line_txt)

    axs[0].axhline(insulation * KV, color="k", ls=":",
                   label=f"assumed insulation level ({insulation * KV:.0f} kV)")
    axs[0].set_ylabel("voltage at far end (kV)")
    axs[0].set_title("Voltage across the protected equipment")
    axs[1].set_ylabel("arrester current (kA)")
    axs[1].set_title("Discharge current")
    for ax in axs:
        ax.set_xlim(0, 60)
        ax.set_xlabel(XLAB_T)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    save(fig, outdir, "fig3_arrester.png")


def study_sweeps(line, dx, outdir, fast=False):
    print("\n[4] Parameter sweeps: arrester rating and separation distance")
    src = Source(r_s=line.z0)
    t_end = 80e-6

    v_refs = np.array([450, 500, 550, 600, 700, 800, 900]) * 1e3
    separations = np.array([0, 30, 60, 120, 200, 300, 500, 1000, 2000], dtype=float)
    if fast:
        v_refs, separations = v_refs[::2], separations[::2]

    peak_v, energy_kj = [], []
    for v_ref in v_refs:
        res = simulate(line, src, np.inf, Arrester(v_ref=v_ref), dx=dx, t_end=t_end)
        peak_v.append(res.peak() * KV)
        energy_kj.append(res.arrester_energy / 1e3)
    print("   V_ref (kV):      ", np.round(v_refs * KV).astype(int).tolist())
    print("   peak (kV):       ", np.round(peak_v, 1).tolist())
    print("   energy (kJ):     ", np.round(energy_kj, 2).tolist())

    peak_d = []
    for d in separations:
        res = simulate(line, src, np.inf, Arrester(position=1.0 - d / line.length),
                       dx=dx, t_end=t_end)
        peak_d.append(res.peak() * KV)
    print("   separation (m):  ", separations.astype(int).tolist())
    print("   peak at load (kV):", np.round(peak_d, 1).tolist())

    fig, (ax, ax_d) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax.plot(v_refs * KV, peak_v, "o-", color="tab:red")
    ax.set_xlabel("arrester V_ref (kV)")
    ax.set_ylabel("peak voltage at equipment (kV)", color="tab:red")
    ax_twin = ax.twinx()
    ax_twin.plot(v_refs * KV, energy_kj, "s--", color="tab:blue")
    ax_twin.set_ylabel("energy absorbed by arrester (kJ)", color="tab:blue")
    ax.set_title("Lower V_ref protects better but absorbs more")
    ax.grid(alpha=0.3)

    ax_d.plot(separations, peak_d, "o-", color="tab:green")
    ax_d.set_xlabel("distance from arrester to equipment (m)")
    ax_d.set_ylabel("peak voltage at equipment (kV)")
    ax_d.set_title("Protective distance")
    ax_d.grid(alpha=0.3)
    save(fig, outdir, "fig4_sweeps.png")


def study_numerics(line, dx, outdir, fast=False):
    print("\n[5] Numerics: convergence, Courant number, instability")
    rl = np.inf
    sharp = Source(r_s=100.0)
    smooth = replace(sharp, onset=0.3e-6)

    dxs = [40.0, 20.0, 10.0, 5.0] + ([] if fast else [2.5])
    curves = {}  # label -> errors
    for label, src, theta in [("backward Euler, real surge", sharp, 1.0),
                              ("Crank-Nicolson, real surge", sharp, 0.5),
                              ("backward Euler, smooth onset", smooth, 1.0),
                              ("Crank-Nicolson, smooth onset", smooth, 0.5)]:
        errs = []
        for d in dxs:
            res = simulate(line, src, rl, dx=d, courant=0.9, t_end=100e-6, theta=theta)
            errs.append(lattice_error(res, line, src, rl))
        curves[label] = np.array(errs)
        order = np.polyfit(np.log(dxs), np.log(errs), 1)[0]
        print(f"   S = 0.9  {label:<30s} RMS err (%) {np.round(100 * np.array(errs), 3).tolist()}"
              f"  observed order {order:.2f}")

    courants = [0.25, 0.5, 0.75, 0.9, 1.0]
    s_curves = {}
    for label, theta in [("backward Euler", 1.0), ("Crank-Nicolson", 0.5)]:
        s_curves[label] = np.array([
            lattice_error(simulate(line, sharp, rl, dx=dx, courant=s, t_end=100e-6, theta=theta),
                          line, sharp, rl) for s in courants])
        print(f"   dx = {dx:g} m  {label:<15s} RMS err (%) vs S {courants}: "
              f"{np.round(100 * s_curves[label], 4).tolist()}")

    bad = simulate(line, sharp, rl, dx=dx, courant=1.02, t_end=60e-6)
    v = bad.v["load"]
    finite = v[np.isfinite(v)]
    biggest = np.abs(finite).max() if finite.size else float("inf")
    print(f"   S = 1.02 -> stable: {bad.stable} (max |V| = {biggest:.2e} V), Courant condition broken")

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    styles = {"backward Euler": "s--", "Crank-Nicolson": "o-"}
    colours = {"backward Euler": "tab:blue", "Crank-Nicolson": "tab:red"}
    for label, errs in curves.items():
        method = "Crank-Nicolson" if "Crank" in label else "backward Euler"
        marker = "o" if "Crank" in label else "s"
        ls = "-" if "smooth" in label else ":"
        axs[0].loglog(dxs, 100 * errs, marker + ls, color=colours[method], label=label)

    # slope-2 guide line, anchored on the coarsest smooth-onset point
    ref = 100 * curves["Crank-Nicolson, smooth onset"][0]
    guide = ref * (np.array(dxs) / dxs[0]) ** 2
    axs[0].loglog(dxs, guide, "k:", lw=0.8, alpha=0.5)
    axs[0].text(12.0, guide[dxs.index(10.0)] * 0.6, "slope 2", fontsize=8, alpha=0.7)
    axs[0].set_xticks(dxs)
    axs[0].set_xticklabels([f"{d:g}" for d in dxs])
    axs[0].minorticks_off()
    axs[0].set_xlabel("grid spacing dx (m)")
    axs[0].set_ylabel("RMS error (%)")
    axs[0].set_title("Grid convergence at S = 0.9")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3, which="both")

    for label, errs in s_curves.items():
        axs[1].plot(courants, 100 * errs, styles[label], color=colours[label], label=label)
    axs[1].set_xlabel("Courant number S = v dt / dx")
    axs[1].set_ylabel("RMS error (%)")
    axs[1].set_title(f"Error vs S (dx = {dx:g} m)\nS = 1 is exact with Crank-Nicolson, S > 1 blows up")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    save(fig, outdir, "fig5_numerics.png")


def study_lossy(line, dx, outdir, fast=False):
    print("\n[6] Lossy line (R' = 0.02 ohm/m), matched load")
    r_per_m = 0.02
    src = Source(r_s=line.z0)
    lossless = simulate(line, src, line.z0, dx=dx, t_end=40e-6)
    lossy = simulate(replace(line, r_per_m=r_per_m), src, line.z0, dx=dx, t_end=40e-6)
    expected = np.exp(-r_per_m * line.length / (2 * line.z0))
    print(f"   peak at far end: lossless {lossless.peak() * KV:.1f} kV, "
          f"lossy {lossy.peak() * KV:.1f} kV")
    print(f"   ratio {lossy.peak() / lossless.peak():.4f}, "
          f"low-loss estimate exp(-R'l / 2Z0) = {expected:.4f}")


def make_animation(line, dx, outdir, fast=False):
    print("\n[7] Animation (arrester at the far end)")
    try:
        from matplotlib.animation import FuncAnimation, PillowWriter
    except ImportError:
        print("   skipped, matplotlib animation / Pillow not available")
        return

    res = simulate(line, Source(r_s=line.z0), np.inf, Arrester(position=1.0),
                   dx=dx, t_end=80e-6, snap_every=40)
    fig, ax = plt.subplots(figsize=(8, 4))
    curve, = ax.plot(res.x / 1e3, res.snap_v[0] * KV, lw=2)
    ax.axhline(600, color="k", ls=":", lw=0.8)
    ax.text(0.02, 610, "arrester V_ref", fontsize=8)
    ax.set_xlim(0, line.length / 1e3)
    ax.set_ylim(-100, 700)
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("voltage (kV)")
    ax.grid(alpha=0.3)
    title = ax.set_title("")

    def update(k):
        curve.set_ydata(res.snap_v[k] * KV)
        title.set_text(f"t = {res.snap_t[k] * US:5.1f} us")
        return curve, title

    ani = FuncAnimation(fig, update, frames=len(res.snap_t), blit=False)
    path = os.path.join(outdir, "surge_animation.gif")
    ani.save(path, writer=PillowWriter(fps=15))
    plt.close(fig)
    print(f"   saved {path}")


STUDIES = {
    "validation": study_validation,
    "bounce": study_bounce,
    "arrester": study_arrester,
    "sweeps": study_sweeps,
    "numerics": study_numerics,
    "lossy": study_lossy,
}


def main():
    ap = argparse.ArgumentParser(description="Lightning surge FDTD studies")
    ap.add_argument("--outdir", default="results", help="where the figures go")
    ap.add_argument("--dx", type=float, default=None, help="grid spacing in m")
    ap.add_argument("--fast", action="store_true", help="coarser grid, fewer sweep points")
    ap.add_argument("--only", nargs="+", choices=list(STUDIES), metavar="STUDY",
                    help=f"run just these: {', '.join(STUDIES)}")
    ap.add_argument("--animate", action="store_true", help="also write a GIF")
    args = ap.parse_args()

    dx = args.dx or (10.0 if args.fast else 5.0)
    os.makedirs(args.outdir, exist_ok=True)
    line = Line()

    print(f"{line.length:.0f} m line, Z0 = {line.z0:.0f} ohm, "
          f"one-way delay {line.delay * US:.2f} us, dx = {dx:g} m "
          f"({round(line.length / dx)} cells)")

    start = time.time()
    for name in (args.only or STUDIES):
        STUDIES[name](line, dx, args.outdir, fast=args.fast)
    if args.animate:
        make_animation(line, dx, args.outdir)
    print(f"\nDone in {time.time() - start:.1f} s, output in {args.outdir}/")


if __name__ == "__main__":
    main()
