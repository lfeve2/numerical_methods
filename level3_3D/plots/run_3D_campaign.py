"""Run and plot the axisymmetric 3D Level 3 phase-change campaign."""

from pathlib import Path
import re
import subprocess
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PROJECT_ROOT / "code"
LOG_DIR = PROJECT_ROOT / "output" / "doe_lvl3_logs"
PLOTS_DIR = PROJECT_ROOT / "plots"
EXECUTABLE = "level3_3D"

LEVEL = 9
BO = 4.0
PR = 1.0
COLLAPSE_THRESHOLD = 0.05

JAKOB_NUMBERS = (0.2, 0.4, 0.6, 0.8)
GALILEI_NUMBERS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


class Case(TypedDict):
    name: str
    ga: float
    ja: float


LINE_PATTERN = re.compile(
    r"t=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Volume=\s*([\d.+\-eE]+)\s*\|\s*"
    r"V_rat=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Pos_x=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Vel_x=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Re=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Chi=\s*([\d.+\-eE]+)\s*\|\s*"
    r"T_b=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Pe=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Nu=\s*([\d.+\-eE]+)"
)


def compile_solver() -> None:
    """Compile the Basilisk solver using the project-local source and output."""
    subprocess.run(
        [
            "qcc",
            "-O2",
            "-Wall",
            "-disable-dimensions",
            "level3_3D.c",
            "-o",
            EXECUTABLE,
            "-lm",
        ],
        cwd=CODE_DIR,
        check=True,
    )


def parse_log(log_path: Path) -> dict[str, np.ndarray]:
    """Extract the quantities needed for plotting from a Basilisk stderr log."""
    values = [[] for _ in range(10)]
    with log_path.open(encoding="utf-8") as log_file:
        for line in log_file:
            match = LINE_PATTERN.search(line)
            if match:
                for index, value in enumerate(match.groups()):
                    values[index].append(float(value))

    if not values[0]:
        raise RuntimeError(f"No simulation data was found in {log_path}.")

    return {
        "t": np.asarray(values[0], dtype=float),
        "V_rat": np.asarray(values[2], dtype=float),
        "Vel_x": np.asarray(values[4], dtype=float),
        "Pe": np.asarray(values[8], dtype=float),
    }


def run_case(case: Case) -> dict[str, np.ndarray]:
    """Run one case and return its parsed diagnostics."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{case['name']}.log"
    command = [
        f"./{EXECUTABLE}",
        str(LEVEL),
        str(case["ga"]),
        str(BO),
        str(PR),
        str(case["ja"]),
        case["name"],
    ]

    print(
        f"Running {case['name']}: LEVEL={LEVEL}, Ga={case['ga']}, "
        f"Bo={BO}, Pr={PR}, Ja={case['ja']}"
    )
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(command, cwd=CODE_DIR, stderr=log_file, check=True)
    return parse_log(log_path)


def first_collapse_index(data: dict[str, np.ndarray]) -> int:
    """Return the first sample where the bubble volume is below the cutoff."""
    indices = np.flatnonzero(data["V_rat"] < COLLAPSE_THRESHOLD)
    if indices.size == 0:
        raise RuntimeError(
            f"No V_rat < {COLLAPSE_THRESHOLD} crossing found in the simulation log."
        )
    return int(indices[0])


def collapse_time_and_mean_pe(
    data: dict[str, np.ndarray], ga: float
) -> tuple[float, float]:
    """Calculate Ga-normalized collapse time and mean Pe before collapse."""
    collapse_index = first_collapse_index(data)
    pe_lifetime = data["Pe"][: collapse_index + 1]
    mean_pe = float(np.mean(pe_lifetime))
    if mean_pe <= 0.0:
        raise RuntimeError(
            "Mean Pe during the collapse lifetime must be positive for a log-log plot."
        )
    return float(data["t"][collapse_index]) / ga, mean_pe


def plot_results(
    jakob_results: dict[str, tuple[Case, dict[str, np.ndarray]]],
    galilei_results: dict[str, tuple[Case, dict[str, np.ndarray]]],
) -> tuple[Path, Path, Path]:
    """Create separate figures for radius, velocity, and lifetime results."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "lines.linewidth": 2.0,
        }
    )

    radius_fig, radius_axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    velocity_fig, velocity_axis = plt.subplots(
        figsize=(7, 5), constrained_layout=True
    )
    for case, data in jakob_results.values():
        mask = data["V_rat"] > COLLAPSE_THRESHOLD
        radius_axis.plot(
            data["t"][mask],
            np.cbrt(data["V_rat"][mask]),
            label=rf"$Ja={case['ja']:.1f}$",
        )
        reference_time = np.linspace(0.0, data["t"][mask][-1], 200)
        reference_radius = 1.0 - (
            4.0
            / np.sqrt(np.pi)
            * case["ja"]
            * np.sqrt(reference_time / (case["ga"] * PR))
        )
        radius_axis.plot(
            reference_time,
            reference_radius,
            "--",
            linewidth=1.3,
            label=rf"P--Z, $Ja={case['ja']:.1f}$",
        )
        velocity_axis.plot(
            data["t"][mask],
            data["Vel_x"][mask],
            label=rf"$Ja={case['ja']:.1f}$",
        )

    radius_axis.set_title("Normalized radius history")
    radius_axis.set_xlabel(r"Dimensionless time $t$")
    radius_axis.set_ylabel(r"$R_{\mathrm{norm}}=\sqrt[3]{V_{\mathrm{rat}}}$")
    radius_axis.grid(True, linestyle="--", alpha=0.6)
    radius_axis.legend(ncol=2)
    radius_path = PLOTS_DIR / "level3_radius_history.png"
    radius_fig.savefig(radius_path, dpi=300)
    plt.close(radius_fig)

    normalized_lifetimes = []
    mean_pes = []
    for case, data in galilei_results.values():
        lifetime, mean_pe = collapse_time_and_mean_pe(data, case["ga"])
        normalized_lifetimes.append(lifetime)
        mean_pes.append(mean_pe)

    lifetimes = np.asarray(normalized_lifetimes)
    mean_pes_array = np.asarray(mean_pes)
    lifetime_fig, lifetime_axis = plt.subplots(
        figsize=(7, 5), constrained_layout=True
    )
    lifetime_axis.loglog(mean_pes_array, lifetimes, "o", label="Simulation")

    reference_pe = np.geomspace(mean_pes_array.min(), mean_pes_array.max(), 200)
    reference_factor = lifetimes[0] * np.sqrt(mean_pes_array[0])
    lifetime_axis.loglog(
        reference_pe,
        reference_factor * reference_pe ** -0.5,
        "--",
        label=r"Florschuetz--Chao: $\propto Pe^{-1/2}$",
    )
    lifetime_axis.set_title("Convective collapse lifetime")
    lifetime_axis.set_xlabel(r"Mean Péclet number $\overline{Pe}$")
    lifetime_axis.set_ylabel(r"$t_{\mathrm{collapse}}/Ga$")
    lifetime_axis.grid(True, which="both", linestyle="--", alpha=0.6)
    lifetime_axis.legend()
    lifetime_path = PLOTS_DIR / "level3_convective_lifetime.png"
    lifetime_fig.savefig(lifetime_path, dpi=300)
    plt.close(lifetime_fig)

    velocity_axis.set_title("Bubble deceleration")
    velocity_axis.set_xlabel(r"Dimensionless time $t$")
    velocity_axis.set_ylabel(r"Vertical velocity $V_x$")
    velocity_axis.grid(True, linestyle="--", alpha=0.6)
    velocity_axis.legend()
    velocity_path = PLOTS_DIR / "level3_bubble_deceleration.png"
    velocity_fig.savefig(velocity_path, dpi=300)
    plt.close(velocity_fig)

    for output_path in (radius_path, velocity_path, lifetime_path):
        print(f"Saved plot to {output_path}")
    return radius_path, velocity_path, lifetime_path


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("--- Compiling the Level 3 Basilisk solver ---")
    compile_solver()

    jakob_results = {}
    for ja in JAKOB_NUMBERS:
        case: Case = {"name": f"Ja_{ja:.1f}", "ga": 50.0, "ja": ja}
        jakob_results[case["name"]] = (case, run_case(case))

    galilei_results = {}
    for ga in GALILEI_NUMBERS:
        case = {"name": f"Ga_{ga}", "ga": float(ga), "ja": 0.6}
        galilei_results[case["name"]] = (case, run_case(case))

    plot_results(jakob_results, galilei_results)


if __name__ == "__main__":
    main()
