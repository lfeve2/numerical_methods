#!/usr/bin/env python3
"""
Level 4 runner and analysis (code/level4_phase_change.c).

Run from anywhere:
  python3 run_and_plot_level4.py                     # all cases, LEVEL 11
  python3 run_and_plot_level4.py --jobs 4            # 4 simulations in parallel
  python3 run_and_plot_level4.py --cases ref Ja_low  # subset
  python3 run_and_plot_level4.py --convergence       # ref case at LEVEL 9, 10, 11, 12
  python3 run_and_plot_level4.py --plots-only        # re-plot existing logs
  python3 run_and_plot_level4.py --skip-existing     # do not re-run finished cases
  python3 run_and_plot_level4.py --snap-dt 0.05      # VTU snapshot interval (default 0.1)

Outputs: logs in output/logs/, VTU snapshots in output/<case>/, figures in plots/.
"""
from __future__ import annotations

import argparse
import csv
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
C_SOURCE = HERE / "code" / "level4_phase_change.c"
EXECUTABLE = HERE / "bin" / "level4"
OUTDIR = HERE / "output"
LOGS_DIR = OUTDIR / "logs"
PLOTS_DIR = HERE / "plots"

LEVEL_DEFAULT = 11
CONVERGENCE_LEVELS = (9, 10, 11, 12)
DOMAIN = 32.0
PR = 1.0
ECL = 1.0e-4
RHOR = 1000.0
R0 = 0.5
Y_INIT = 6.0          # initial bubble height (5.5 D above the closed bottom wall)
SNAP_DT_DEFAULT = 0.1 # time between VTU snapshots
SMOOTH_WINDOW = 0.1   # time window used to differentiate the logged trajectory

# name, Ga, Bo, Pr, Ja, Cl, recoil, label
# One-factor-at-a-time around the reference case of the write-up.
# Ja is the bubble Jakob number rho_l cp dT / (rho_v L_v) (as in Level 3).
# Ga also changes alpha_l = 1/(Ga Pr): the Ga sweep is a coupled
# hydrodynamic / thermal study.
CASES = [
    ("ref",        50., 4.0, PR, 0.60, 0.02, 1.0, r"Reference"),
    ("Ja_low",     50., 4.0, PR, 0.20, 0.02, 1.0, r"$Ja=0.2$"),
    ("Ja_high",    50., 4.0, PR, 1.50, 0.02, 1.0, r"$Ja=1.5$"),
    ("Bo_low",     50., 0.5, PR, 0.60, 0.02, 1.0, r"$Bo=0.5$"),
    ("Cl_zero",    50., 4.0, PR, 0.60, 0.00, 1.0, r"$Cl=0$"),
    ("Cl_high",    50., 4.0, PR, 0.60, 0.10, 1.0, r"$Cl=0.10$"),
    ("Ga_low",     30., 4.0, PR, 0.60, 0.02, 1.0, r"$Ga=30$"),
    ("Ga_high",    80., 4.0, PR, 0.60, 0.02, 1.0, r"$Ga=80$"),
    ("recoil_off", 50., 4.0, PR, 0.60, 0.02, 0.0, r"no recoil"),
]

COLORS = {
    "ref": "black", "Ja_low": "#1f77b4", "Ja_high": "#d62728",
    "Bo_low": "#17becf", "Cl_zero": "#7f7f7f", "Cl_high": "#9467bd",
    "Ga_low": "#2ca02c", "Ga_high": "#8c564b", "recoil_off": "#ff7f0e",
}

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
PAIR_RE = re.compile(rf"([A-Za-z_]+)\s*=\s*({NUMBER})")


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 12,
        "legend.fontsize": 9, "lines.linewidth": 2.0, "figure.dpi": 120,
        "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
    })


def compile_code() -> None:
    EXECUTABLE.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["qcc", "-O2", "-Wall", "-disable-dimensions",
           str(C_SOURCE.relative_to(HERE)), "-o", str(EXECUTABLE.relative_to(HERE)), "-lm"]
    print("[compile]", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)


def case_by_name(name: str):
    for c in CASES:
        if c[0] == name:
            return c
    raise ValueError(f"Unknown case: {name}")


def run_one(run_name: str, level: int, case, skip_existing: bool, snap_dt: float) -> None:
    _, ga, bo, pr, ja, cl, recoil, _ = case
    log_path = LOGS_DIR / f"{run_name}.txt"
    if skip_existing and log_path.exists() and "# STOP" in log_path.read_text(errors="replace"):
        print(f"[run] keeping existing log: {log_path.name}")
        return
    # CLI: [LEVEL] [Ga] [Bo] [Pr] [Ja] [Cl] [EcL] [casename] [recoil] [L0] [y_init] [snap_dt]
    cmd = [str(EXECUTABLE), str(level), str(ga), str(bo), str(pr), str(ja),
           str(cl), str(ECL), run_name, str(recoil), str(DOMAIN), str(Y_INIT), str(snap_dt)]
    print(f"[run] {run_name}: LEVEL={level} Ga={ga:g} Bo={bo:g} Pr={pr:g} "
          f"Ja={ja:g} Cl={cl:g} recoil={recoil:g}")
    with log_path.open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=HERE)
    print(f"[run] {run_name} finished")


def run_all(jobs: list[tuple[str, int, tuple]], n_parallel: int, skip_existing: bool,
            snap_dt: float) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=n_parallel) as pool:
        futures = [pool.submit(run_one, name, lvl, case, skip_existing, snap_dt)
                   for name, lvl, case in jobs]
        for fut in futures:
            fut.result()


def smooth_in_time(t: np.ndarray, y: np.ndarray, window: float) -> np.ndarray:
    """Centred moving average of y over a time window (t is not uniform)."""
    out = np.empty_like(y)
    lo = np.searchsorted(t, t - window / 2.0, side="left")
    hi = np.searchsorted(t, t + window / 2.0, side="right")
    csum = np.concatenate(([0.0], np.cumsum(y)))
    out[:] = (csum[hi] - csum[lo]) / np.maximum(hi - lo, 1)
    return out


def parse_log(path: Path, ga: float | None = None) -> dict[str, np.ndarray]:
    rows = []
    with path.open("r", errors="replace") as stream:
        for line in stream:
            if not line.startswith("t="):
                continue
            pairs = {k: float(v) for k, v in PAIR_RE.findall(line)}
            if "t" in pairs and "V_rat" in pairs:
                rows.append(pairs)
    keys = sorted({k for row in rows for k in row})
    data = {k: np.asarray([row.get(k, np.nan) for row in rows]) for k in keys}
    if rows:
        data["R_norm"] = np.sqrt(np.maximum(data["V_rat"], 0.0))
        lg = np.where(data["L_G"] > 1e-8, data["L_G"], np.nan)
        data["mdot_mean"] = data["mdot_tot"] / lg
        data["source_int"] = data["mdot_tot"] * (RHOR - 1.0)
        data["dAdt_num"] = np.gradient(data["Aire"], data["t"])
        # Rise velocity of the bubble = time derivative of its centroid height.
        # The vapour-averaged velocity Vel_y also contains the internal vapour
        # flow driven by the expansion source and overestimates the rise
        # velocity (by 2 to 15 % depending on Ja).
        t = data["t"]
        data["U_rise"] = smooth_in_time(t, np.gradient(data["Pos_y"], t), SMOOTH_WINDOW)
        # Bubble Peclet number Pe = U D_eq / alpha_l, alpha_l = 1/(Ga Pr)
        if ga is not None:
            d_eq = 2.0 * R0 * data["R_norm"]
            data["Pe"] = data["U_rise"] * d_eq * ga * PR
        # Below 2% of the initial volume the bubble spans only a few cells and
        # its vapour-averaged velocity is dominated by the condensation inflow.
        tiny = data["V_rat"] < 0.02
        for key in ("Vel_y", "Vel_x", "U_rise", "Pe", "Re", "Chi", "Nu"):
            if key in data:
                data[key] = np.where(tiny, np.nan, data[key])
    return data


def load(names: list[str]) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for name in names:
        path = LOGS_DIR / f"{name}.txt"
        if not path.exists():
            print(f"[plots] no log for {name}")
            continue
        ga = case_by_name(name.split("_L")[0])[1] if not name.startswith("ref_L") else 50.0
        d = parse_log(path, ga)
        if d.get("t") is not None and d["t"].size:
            out[name] = d
    return out


def savefig(fig, filename: str) -> None:
    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def plot_series(data, names, key, ylabel, title, filename, xkey="t",
                xlabel=r"Dimensionless time $t^*$", labels=None, colors=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name in names:
        if name not in data:
            continue
        label = labels[name] if labels else case_by_name(name)[7]
        color = colors[name] if colors else COLORS[name]
        ax.plot(data[name][xkey], data[name][key], color=color, label=label)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    savefig(fig, filename)


def generate_plots(data) -> None:
    ja = ["Ja_low", "ref", "Ja_high"]
    plot_series(data, ja, "R_norm", r"$R_{eq}/R_0$",
                "Bubble shrinkage: Jakob number", "fig01_radius_Ja.png")
    plot_series(data, ja, "U_rise", r"$U_{b}^* = dy_b/dt$",
                "Rise velocity during condensation", "fig02_velocity_Ja.png")
    plot_series(data, ja, "Pos_y", r"$y_b^*$",
                "Bubble trajectory", "fig03_trajectory_Ja.png")
    plot_series(data, ja, "U_rise", r"$U_b^* = dy_b/dt$", "Rise velocity vs bubble size",
                "fig04_velocity_vs_radius_Ja.png",
                xkey="R_norm", xlabel=r"$R_{eq}/R_0$")
    plot_series(data, ["Bo_low", "ref"], "R_norm", r"$R_{eq}/R_0$",
                "Bond number", "fig05_radius_Bo.png")
    plot_series(data, ["Bo_low", "ref"], "Chi", r"$\chi$",
                "Aspect ratio", "fig06_aspect_ratio_Bo.png")
    plot_series(data, ["Cl_zero", "ref", "Cl_high"], "R_norm", r"$R_{eq}/R_0$",
                "Clausius-Clapeyron parameter", "fig07_radius_Cl.png")
    plot_series(data, ["Cl_zero", "ref", "Cl_high"], "Tsat", r"$T_{sat}^*$",
                "Saturation temperature of the bubble", "fig08_Tsat_Cl.png")
    plot_series(data, ["Ga_low", "ref", "Ga_high"], "R_norm", r"$R_{eq}/R_0$",
                "Galilei number (coupled viscosity / diffusivity)",
                "fig09_radius_Ga.png")
    plot_series(data, ja, "mdot_mean", r"$\langle \dot m^*\rangle_\Gamma$",
                "Mean interfacial mass flux (< 0: condensation)",
                "fig10_mass_flux_Ja.png")
    # Nusselt number vs bubble Peclet number, compared with the boundary-layer
    # (Boussinesq / Levich) result for a clean interface in potential flow,
    # Nu = (2/sqrt(pi)) Pe^(1/2). Ja and Ga cases should fall on one curve.
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name in ["Ja_low", "ref", "Ja_high", "Ga_low", "Ga_high"]:
        if name not in data:
            continue
        d = data[name]
        ok = (d["t"] > 0.5) & (d["Pe"] > 1.0) & np.isfinite(d["Nu"])
        ax.plot(d["Pe"][ok], d["Nu"][ok], color=COLORS[name], label=case_by_name(name)[7])
    pe = np.logspace(0, np.log10(500.0), 50)
    ax.plot(pe, 2.0 / np.sqrt(np.pi) * np.sqrt(pe), "k--", lw=1.2,
            label=r"$Nu = (2/\sqrt{\pi})\,Pe^{1/2}$ (potential flow)")
    ax.set(xscale="log", yscale="log", xlabel=r"$Pe = U_b D_{eq}/\alpha_l$", ylabel=r"$Nu$",
           title="Interfacial Nusselt number vs Peclet number")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    savefig(fig, "fig11_nusselt_Pe.png")
    plot_series(data, ["ref", "recoil_off"], "R_norm", r"$R_{eq}/R_0$",
                "Effect of the recoil pressure", "fig12_recoil.png")

    # Mass balance: measured dA/dt vs Stefan prediction (1/rho_v) int mdot dl
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name in ja:
        if name in data:
            d = data[name]
            ax.plot(d["t"], d["dAdt_num"], color=COLORS[name], alpha=0.5,
                    label=case_by_name(name)[7] + " measured")
            ax.plot(d["t"], d["dAdt_pred"], "--", color=COLORS[name],
                    label=case_by_name(name)[7] + r" $\oint \dot m\,dl/\rho_v$")
    ax.set(xlabel=r"$t^*$", ylabel=r"$dA_b/dt$", title="Vapour mass balance")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    savefig(fig, "fig13_mass_balance.png")

    # Clausius-Clapeyron closure vs Navier-Stokes vapour pressure
    if "ref" in data:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.plot(data["ref"]["t"], data["ref"]["p_v"], "k", label="closure (hydrostatic + Laplace + recoil)")
        ax.plot(data["ref"]["t"], data["ref"]["p_vnum"], "r", alpha=0.6, label="Navier-Stokes vapour pressure")
        ax.set(xlabel=r"$t^*$", ylabel=r"$p_v^*$", title="Vapour pressure: model vs solver")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        savefig(fig, "fig14_vapour_pressure_check.png")


def generate_convergence_plots(data) -> None:
    names = [f"ref_L{lvl}" for lvl in CONVERGENCE_LEVELS]
    labels = {f"ref_L{lvl}": f"LEVEL {lvl} ($D/\\Delta={2**lvl / DOMAIN:g}$)"
              for lvl in CONVERGENCE_LEVELS}
    cmap = plt.get_cmap("viridis")
    colors = {n: cmap(i / max(len(names) - 1, 1)) for i, n in enumerate(names)}
    for key, ylabel, fname in [("R_norm", r"$R_{eq}/R_0$", "conv01_radius.png"),
                               ("Pos_y", r"$y_b^*$", "conv02_trajectory.png"),
                               ("U_rise", r"$U_b^* = dy_b/dt$", "conv03_velocity.png")]:
        plot_series(data, names, key, ylabel, "Mesh convergence (reference case)",
                    fname, labels=labels, colors=colors)


def collapse_time(d) -> float:
    idx = np.where(d["V_rat"] < 0.05)[0]
    return float(d["t"][idx[0]]) if idx.size else float("nan")


def write_summary(data, filename: str = "case_summary.csv") -> None:
    path = OUTDIR / filename
    with path.open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["case", "t_end", "t_collapse(V/V0<5%)", "y_collapse", "rise_collapse",
                    "max_U_rise", "max_Vel_y", "min_Tsat", "max_Tsat",
                    "max_recoil_over_laplace"])
        for name, d in data.items():
            tc = collapse_time(d)
            yc = float(np.interp(tc, d["t"], d["Pos_y"])) if np.isfinite(tc) else float("nan")
            # Recoil pressure mdot^2 (1/rho_v - 1/rho_l) relative to the Laplace
            # pressure 2 pi / (Bo L_G) (shows why the recoil term is negligible).
            bo = case_by_name(name.split("_L")[0])[2] if not name.startswith("ref_L") else 4.0
            recoil = d["mdmax"] ** 2 * (RHOR - 1.0)
            laplace = 2.0 * np.pi / (bo * np.where(d["L_G"] > 1e-8, d["L_G"], np.nan))
            ratio = np.nanmax(np.where(d["V_rat"] > 0.02, recoil / laplace, np.nan))
            w.writerow([name, d["t"][-1], tc, yc, yc - d["Pos_y"][0],
                        np.nanmax(d["U_rise"]), np.nanmax(d["Vel_y"]),
                        np.nanmin(d["Tsat"]), np.nanmax(d["Tsat"]), ratio])
    print(f"[summary] wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", type=int, default=LEVEL_DEFAULT)
    parser.add_argument("--jobs", type=int, default=1, help="simulations run in parallel")
    parser.add_argument("--cases", nargs="+", help="subset of case names")
    parser.add_argument("--convergence", action="store_true",
                        help="run/plot the reference case at LEVEL 9 to 12")
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--snap-dt", type=float, default=SNAP_DT_DEFAULT,
                        help="time between VTU snapshots")
    args = parser.parse_args()

    configure_matplotlib()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    if args.convergence:
        jobs = [(f"ref_L{lvl}", lvl, case_by_name("ref")) for lvl in CONVERGENCE_LEVELS]
    else:
        names = args.cases or [c[0] for c in CASES]
        jobs = [(n, args.level, case_by_name(n)) for n in names]

    if not args.plots_only:
        compile_code()
        run_all(jobs, args.jobs, args.skip_existing, args.snap_dt)

    data = load([j[0] for j in jobs])
    if not data:
        raise RuntimeError(f"No usable logs in {LOGS_DIR}")
    if args.convergence:
        generate_convergence_plots(data)
        write_summary(data, "convergence_summary.csv")
    else:
        generate_plots(data)
        write_summary(data)
    print(f"[plots] figures in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
