#!/usr/bin/env python3
"""
Level-4 Basilisk runner and analysis for level4_phase_change.c.

Run from the directory containing this script and level4_phase_change.c:
  python3 run_and_plot_level4.py
  python3 run_and_plot_level4.py --plots-only
  python3 run_and_plot_level4.py --skip-existing
  python3 run_and_plot_level4.py --level 9 --cases ref Ja_low Ja_high
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
C_SOURCE = HERE / "level4_phase_change.c"
EXECUTABLE = HERE / "level4"
OUTDIR = Path(os.environ.get("LEVEL4_OUTDIR", HERE / "output_level4"))
LOGS_DIR = OUTDIR / "logs"
PLOTS_DIR = OUTDIR / "plots"

LEVEL_DEFAULT = 8
PR = 1.0
EC = 1.0e-4
RHOR = 1000.0
R0 = 0.5

# One-factor-at-a-time comparisons around the reference case.
# Ga also changes alpha_l = 1/(Ga * Pr), so its sweep is a coupled
# hydrodynamic / thermal-diffusion study.
CASES = [
    ("ref",      50., 4., PR, 0.60, 0.02, r"Reference"),
    ("Ja_low",   50., 4., PR, 0.20, 0.02, r"$Ja=0.20$"),
    ("Ja_high",  50., 4., PR, 1.20, 0.02, r"$Ja=1.20$"),
    ("Cl_zero",  50., 4., PR, 0.60, 0.00, r"$Cl=0$"),
    ("Cl_high",  50., 4., PR, 0.60, 0.08, r"$Cl=0.08$"),
    ("Bo_low",   50., 2., PR, 0.60, 0.02, r"$Bo=2$"),
    ("Bo_high",  50., 8., PR, 0.60, 0.02, r"$Bo=8$"),
    ("Ga_low",   30., 4., PR, 0.60, 0.02, r"$Ga=30$"),
    ("Ga_high",  80., 4., PR, 0.60, 0.02, r"$Ga=80$"),
]

COLORS = {
    "ref": "black",
    "Ja_low": "#1f77b4",
    "Ja_high": "#d62728",
    "Cl_zero": "#7f7f7f",
    "Cl_high": "#9467bd",
    "Bo_low": "#17becf",
    "Bo_high": "#ff7f0e",
    "Ga_low": "#2ca02c",
    "Ga_high": "#8c564b",
}

RAW_FIELDS = [
    "t", "Aire", "V_rat", "Pos_y", "Vel_y", "Re", "Chi", "T_b", "mdot_tot", "Nu"
]
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
PAIR_RE = re.compile(rf"([A-Za-z_]+)\s*=\s*({NUMBER})")


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def compile_code() -> None:
    if not C_SOURCE.is_file():
        raise FileNotFoundError(f"Missing C source: {C_SOURCE}")
    cmd = [
        "qcc", "-O2", "-Wall", "-disable-dimensions",
        C_SOURCE.name, "-o", EXECUTABLE.name, "-lm"
    ]
    print("[compile]", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=HERE)


def selected_cases(names: list[str] | None):
    if not names:
        return CASES
    unknown = sorted(set(names) - {c[0] for c in CASES})
    if unknown:
        raise ValueError(f"Unknown case(s): {', '.join(unknown)}")
    return [c for c in CASES if c[0] in names]


def run_simulations(level: int, cases, skip_existing: bool) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    for i, (name, ga, bo, pr, ja, cl, _) in enumerate(cases, 1):
        log_path = LOGS_DIR / f"{name}.txt"
        if skip_existing and log_path.exists() and log_path.stat().st_size > 0:
            print(f"[run] keeping existing log: {log_path.name}")
            continue

        # Exact CLI order in level4_phase_change.c:
        # [LEVEL] [Ga] [Bo] [Pr] [Ja] [Cl] [EcL] [casename]
        casename_rel = f"level4/{name}"
        cmd = [
            str(EXECUTABLE),
            str(level),
            str(ga),
            str(bo),
            str(pr),
            str(ja),
            str(cl),
            str(EC),
            casename_rel,
        ]
        print(
            f"[run {i}/{len(cases)}] {name} (LEVEL={level}): "
            f"Ga={ga:g}, Bo={bo:g}, Pr={pr:g}, Ja={ja:g}, Cl={cl:g}, EcL={EC:g}"
        )
        with log_path.open("w") as log:
            subprocess.run(
                cmd, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=HERE
            )


def parse_log(path: Path) -> dict[str, np.ndarray]:
    rows = []
    with path.open("r", errors="replace") as stream:
        for line in stream:
            pairs = {k: float(v) for k, v in PAIR_RE.findall(line)}
            if "t" in pairs and "V_rat" in pairs:
                rows.append(pairs)

    result = {}
    for key in RAW_FIELDS:
        result[key] = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)

    if result["t"].size:
        v_rat = np.maximum(result["V_rat"], 0.0)
        r_norm = np.sqrt(v_rat)
        perimeter_eq = np.maximum(2.0 * np.pi * R0 * r_norm, 1e-8)

        result["R_norm"] = r_norm
        result["mdot_mean"] = result["mdot_tot"] / perimeter_eq
        result["source_int"] = result["mdot_tot"] * (RHOR - 1.0)
    else:
        result["R_norm"] = np.array([], dtype=float)
        result["mdot_mean"] = np.array([], dtype=float)
        result["source_int"] = np.array([], dtype=float)

    return result


def load_data(cases) -> dict[str, dict[str, np.ndarray]]:
    data = {}
    for case in cases:
        name = case[0]
        path = LOGS_DIR / f"{name}.txt"
        if not path.exists():
            print(f"[plots] no log for {name}")
            continue
        parsed = parse_log(path)
        if parsed["t"].size:
            data[name] = parsed
        else:
            print(f"[plots] no recognised time-series rows in {path}")
    return data


def savefig(fig, filename: str) -> None:
    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def label_for(name: str, cases) -> str:
    return next(c[6] for c in cases if c[0] == name)


def plot_series(data, cases, names, key, ylabel, title, filename,
                xkey="t", xlabel=r"Dimensionless time $t^*$"):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    has_line = False
    for name in names:
        if name in data:
            ax.plot(
                data[name][xkey],
                data[name][key],
                color=COLORS[name],
                label=label_for(name, cases),
            )
            has_line = True
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, alpha=0.25)
    if has_line:
        ax.legend(frameon=False)
    savefig(fig, filename)


def generate_plots(data, cases) -> None:
    if not data:
        raise RuntimeError(f"No usable logs found in {LOGS_DIR}")
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # A. Main response: condensation-driven bubble shrinkage.
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "R_norm",
        r"$R_{\rm eq}/R_0$", r"Bubble shrinkage: Jakob-number sensitivity",
        "fig01_radius_vs_time_Ja.png"
    )
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "V_rat",
        r"$V_v/V_{v,0}$", r"Vapour-volume decay: Jakob-number sensitivity",
        "fig02_vapour_volume_vs_time_Ja.png"
    )

    # B. Buoyancy / momentum response while the bubble condenses.
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "Vel_y",
        r"$U_{b,y}^*$", "Bubble rise velocity during condensation",
        "fig03_rise_velocity_vs_time_Ja.png"
    )
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "Pos_y",
        r"$y_b^*$", "Bubble-centre trajectory",
        "fig04_trajectory_Ja.png"
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name in ["Ja_low", "ref", "Ja_high"]:
        if name in data:
            ax.plot(
                data[name]["R_norm"],
                data[name]["Vel_y"],
                color=COLORS[name],
                label=label_for(name, cases),
            )
    ax.set(
        xlabel=r"$R_{\rm eq}/R_0$",
        ylabel=r"$U_{b,y}^*$",
        title="Rise velocity versus equivalent bubble radius",
    )
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    savefig(fig, "fig05_velocity_vs_radius_Ja.png")

    # C. Clausius-Clapeyron coupling: radius and vapour temperature.
    plot_series(
        data, cases, ["Cl_zero", "ref", "Cl_high"], "R_norm",
        r"$R_{\rm eq}/R_0$", r"Pressure-dependent saturation: $Cl$ sensitivity",
        "fig06_radius_vs_time_Cl.png"
    )
    plot_series(
        data, cases, ["Cl_zero", "ref", "Cl_high"], "T_b",
        r"$\langle T_v^*\rangle$", "Mean vapour temperature",
        "fig07_vapour_temperature_Cl.png"
    )

    # D. Capillary / gravity balance and viscous effects.
    plot_series(
        data, cases, ["Bo_low", "ref", "Bo_high"], "R_norm",
        r"$R_{\rm eq}/R_0$", r"Bond-number sensitivity",
        "fig08_radius_vs_time_Bo.png"
    )
    plot_series(
        data, cases, ["Ga_low", "ref", "Ga_high"], "R_norm",
        r"$R_{\rm eq}/R_0$", r"$Ga$ sensitivity (coupled viscosity/diffusivity)",
        "fig09_radius_vs_time_Ga.png"
    )

    # E. Signed Stefan diagnostics (mdot < 0 is condensation).
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "mdot_mean",
        r"$\langle \dot m^*\rangle_\Gamma$",
        "Mean interfacial mass flux (negative = condensation)",
        "fig10_signed_mass_flux.png"
    )
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "mdot_tot",
        r"$\int_\Gamma \dot m^*\,ds^*$",
        "Total integrated interfacial mass flux",
        "fig11_total_mass_flux.png"
    )
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "source_int",
        r"$\int \nabla\cdot\mathbf{u}^*\,dV^*$",
        "Integrated volumetric phase-change sink",
        "fig12_integrated_divergence_source.png"
    )

    # F. Bubble deformation and interfacial heat transfer.
    plot_series(
        data, cases, ["Bo_low", "ref", "Bo_high"], "Chi",
        r"$\chi = a/b$", "Bubble aspect ratio evolution",
        "fig13_aspect_ratio_Bo.png"
    )
    plot_series(
        data, cases, ["Ja_low", "ref", "Ja_high"], "Nu",
        r"$\overline{Nu}$", "Mean interfacial Nusselt number",
        "fig14_nusselt_number_Ja.png"
    )

    write_summary(data, cases)
    print(f"[plots] wrote figures to {PLOTS_DIR}")


def write_summary(data, cases) -> None:
    path = OUTDIR / "case_summary.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "case", "Ga", "Bo", "Pr", "Ja", "Cl", "EcL",
            "last_t", "last_R_over_R0", "last_vapour_volume_ratio",
            "last_Pos_y", "last_Vel_y", "last_T_b",
            "last_signed_mdot_mean", "last_mdot_tot", "last_Nu",
        ])
        for name, ga, bo, pr, ja, cl, _ in cases:
            if name not in data:
                continue
            d = data[name]
            writer.writerow([
                name, ga, bo, pr, ja, cl, EC,
                d["t"][-1], d["R_norm"][-1], d["V_rat"][-1],
                d["Pos_y"][-1], d["Vel_y"][-1], d["T_b"][-1],
                d["mdot_mean"][-1], d["mdot_tot"][-1], d["Nu"][-1],
            ])
    print(f"[summary] wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=LEVEL_DEFAULT)
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--cases", nargs="+", help="subset of case names")
    args = parser.parse_args()

    cases = selected_cases(args.cases)
    configure_matplotlib()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if not args.plots_only:
        compile_code()
        run_simulations(args.level, cases, args.skip_existing)
    generate_plots(load_data(cases), cases)


if __name__ == "__main__":
    main()