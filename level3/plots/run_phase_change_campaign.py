"""Run and plot the Level 3 phase-change bubble-collapse campaign."""

from pathlib import Path
import argparse
import re
import subprocess
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = PROJECT_ROOT / "code"
LOG_DIR = PROJECT_ROOT / "output" / "doe_lvl3_logs"
PLOTS_DIR = PROJECT_ROOT / "plots"
EXECUTABLE = "level3_phase_change"

LEVEL = 9
BO = 4.0
PR = 1.0
COLLAPSE_THRESHOLD = 0.05
RADIUS_TIME_ZOOM_MAX = 1.0

JAKOB_NUMBERS = (0.2, 0.4, 0.6, 0.8)
GALILEI_NUMBERS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


class Case(TypedDict):
    name: str
    ga: float
    ja: float


LINE_PATTERN = re.compile(
    r"t=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Aire=\s*([\d.+\-eE]+)\s*\|\s*"
    r"V_rat=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Pos_y=\s*([\d.+\-eE]+)\s*\|\s*"
    r"Vel_y=\s*([\d.+\-eE]+)\s*\|\s*"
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
            "level3_phase_change.c",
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
        "Vel_y": np.asarray(values[4], dtype=float),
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
) -> tuple[Path, Path, Path, Path]:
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
    zoomed_radius_fig, zoomed_radius_axis = plt.subplots(
        figsize=(7, 5), constrained_layout=True
    )
    zoomed_radius_values = []
    velocity_fig, velocity_axis = plt.subplots(
        figsize=(7, 5), constrained_layout=True
    )
    for case, data in jakob_results.values():
        mask = data["V_rat"] > COLLAPSE_THRESHOLD
        radius_axis.plot(
            data["t"][mask],
            np.sqrt(data["V_rat"][mask]),
            label=rf"$Ja={case['ja']:.1f}$",
        )
        zoom_mask = mask & (data["t"] <= RADIUS_TIME_ZOOM_MAX)
        zoomed_radius_axis.plot(
            data["t"][zoom_mask],
            np.sqrt(data["V_rat"][zoom_mask]),
            label=rf"$Ja={case['ja']:.1f}$",
        )
        zoomed_radius_values.extend(np.sqrt(data["V_rat"][zoom_mask]))
        velocity_axis.plot(
            data["t"][mask],
            data["Vel_y"][mask],
            label=rf"$Ja={case['ja']:.1f}$",
        )

    radius_axis.set_title("Normalized radius history")
    radius_axis.set_xlabel(r"Dimensionless time $t$")
    radius_axis.set_ylabel(r"$R_{\mathrm{norm}}=\sqrt{V_{\mathrm{rat}}}$")
    radius_axis.grid(True, linestyle="--", alpha=0.6)
    radius_axis.legend(ncol=2)
    radius_path = PLOTS_DIR / "level3_radius_history.png"
    radius_fig.savefig(radius_path, dpi=300)
    plt.close(radius_fig)

    zoomed_radius_axis.set_title("Normalized radius history (0 <= t <= 1)")
    zoomed_radius_axis.set_xlabel(r"Dimensionless time $t$")
    zoomed_radius_axis.set_ylabel(r"$R_{\mathrm{norm}}=\sqrt{V_{\mathrm{rat}}}$")
    zoomed_radius_axis.set_xlim(0.0, RADIUS_TIME_ZOOM_MAX)
    radius_min = min(zoomed_radius_values)
    radius_max = max(zoomed_radius_values)
    radius_margin = 0.05 * (radius_max - radius_min)
    zoomed_radius_axis.set_ylim(
        radius_min - radius_margin,
        radius_max + radius_margin,
    )
    zoomed_radius_axis.grid(True, linestyle="--", alpha=0.6)
    zoomed_radius_axis.legend(ncol=2)
    zoomed_radius_path = PLOTS_DIR / "level3_radius_history_zoomed.png"
    zoomed_radius_fig.savefig(zoomed_radius_path, dpi=300)
    plt.close(zoomed_radius_fig)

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
    velocity_axis.set_ylabel(r"Vertical velocity $V_y$")
    velocity_axis.grid(True, linestyle="--", alpha=0.6)
    velocity_axis.legend()
    velocity_path = PLOTS_DIR / "level3_bubble_deceleration.png"
    velocity_fig.savefig(velocity_path, dpi=300)
    plt.close(velocity_fig)

    for output_path in (
        radius_path,
        zoomed_radius_path,
        velocity_path,
        lifetime_path,
    ):
        print(f"Saved plot to {output_path}")
    return radius_path, zoomed_radius_path, velocity_path, lifetime_path


def plot_jakob_radius_zoom(
    jakob_results: dict[str, tuple[Case, dict[str, np.ndarray]]],
) -> Path:
    """Plot the Ja radius histories from already-generated log files."""
    figure, axis = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for case, data in jakob_results.values():
        mask = (data["V_rat"] > COLLAPSE_THRESHOLD) & (
            data["t"] <= RADIUS_TIME_ZOOM_MAX
        )
        axis.plot(
            data["t"][mask],
            np.sqrt(data["V_rat"][mask]),
            label=rf"$Ja={case['ja']:.1f}$",
        )

    axis.set_title("Normalized radius history (0 <= t <= 1)")
    axis.set_xlabel(r"Dimensionless time $t$")
    axis.set_ylabel(r"$R_{\mathrm{norm}}=\sqrt{V_{\mathrm{rat}}}$")
    axis.set_xlim(0.0, RADIUS_TIME_ZOOM_MAX)
    axis.set_ylim(0.0, 1.05)
    axis.grid(True, linestyle="--", alpha=0.6)
    axis.legend(ncol=2)
    output_path = PLOTS_DIR / "level3_radius_history_zoomed.png"
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    print(f"Saved plot to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--from-logs",
        action="store_true",
        help="Create the Ja radius plot without rerunning simulations.",
    )
    arguments = parser.parse_args()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    if arguments.from_logs:
        jakob_results = {}
        for ja in JAKOB_NUMBERS:
            case: Case = {"name": f"Ja_{ja:.1f}", "ga": 50.0, "ja": ja}
            jakob_results[case["name"]] = (
                case,
                parse_log(LOG_DIR / f"{case['name']}.log"),
            )
        galilei_results = {}
        for ga in GALILEI_NUMBERS:
            case = {"name": f"Ga_{ga}", "ga": float(ga), "ja": 0.6}
            galilei_results[case["name"]] = (
                case,
                parse_log(LOG_DIR / f"{case['name']}.log"),
            )
        plot_results(jakob_results, galilei_results)
        return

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
