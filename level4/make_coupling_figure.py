"""Figure for the 'New interfacial coupling' slide (Clausius-Clapeyron + recoil).

(a) T_sat(t) for Cl = 0, 0.02, 0.1 and the two pressure contributions that drive it
(b) collapse time vs Cl, with the simple estimate t_c(Cl=0) / <T_sat>
recoil: only printed (ratio to Laplace, t_c with and without)

Usage: python3 make_coupling_figure.py [--copy-to DIR]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import run_and_plot_level4 as r

OUT = r.PLOTS_DIR / "field04_interfacial_coupling.png"
CL_CASES = [("Cl_zero", 0.0, "#7f7f7f"), ("ref", 0.02, "#1f77b4"), ("Cl_high", 0.10, "#d62728")]


def recoil_ratio(d, bo=4.0):
    recoil = d["mdmax"] ** 2 * (r.RHOR - 1.0)
    laplace = 2.0 * np.pi / (bo * np.where(d["L_G"] > 1e-8, d["L_G"], np.nan))
    return np.where(d["V_rat"] > 0.02, recoil / laplace, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy-to", type=Path)
    args = ap.parse_args()

    data = r.load(["Cl_zero", "ref", "Cl_high", "recoil_off", "Ja_high"])
    tc = {k: r.collapse_time(v) for k, v in data.items()}

    plt.rcParams.update({"font.size": 11})
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # (a) saturation temperature
    ax = axs[0]
    for name, cl, col in CL_CASES:
        d = data[name]
        m = d["t"] <= tc[name]
        ax.plot(d["t"][m], d["Tsat"][m], color=col, lw=2, label=fr"$Cl={cl:g}$")
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    d = data["Cl_high"]
    i_min = np.nanargmin(np.where(d["t"] <= tc["Cl_high"], d["Tsat"], np.nan))
    ax.annotate("rising: hydrostatic\npressure drops", xy=(2.2, 0.955), xytext=(0.1, 0.895),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.annotate("shrinking: Laplace\npressure $2\\pi/(Bo\\,L_\\Gamma)$ rises",
                xy=(d["t"][i_min] + 0.3, d["Tsat"][i_min] + 0.005), xytext=(1.9, 0.838),
                fontsize=10, arrowprops=dict(arrowstyle="->", color="0.3"))
    ax.set(xlabel=r"$t^*$", ylabel=r"$T^*_{sat} = 1 + Cl\,(p_v^* - p_{ref}^*)$",
           title="(a) Saturation temperature follows pressure", ylim=(0.82, 1.08))
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, alpha=0.25)

    # (b) collapse time vs Cl
    ax = axs[1]
    tc0 = tc["Cl_zero"]
    for name, cl, col in CL_CASES:
        d = data[name]
        m = d["t"] <= tc[name]
        ax.plot(cl, tc[name], "o", ms=10, color=col, zorder=3)
        pct = 100 * (tc[name] / tc0 - 1)
        txt = f"{tc[name]:.2f}" + ("" if cl == 0 else f"  (+{pct:.1f}%)")
        ax.annotate(txt, (cl, tc[name]), xytext=(-8 if cl == 0.1 else 8, 8),
                    textcoords="offset points", ha="right" if cl == 0.1 else "left", fontsize=10)
    ax.set(xlabel=r"$Cl$", ylabel=r"collapse time $t_c^*$",
           title="(b) Lower $T_{sat}$ = less subcooling = slower", xlim=(-0.01, 0.115),
           ylim=(3.85, 4.27))
    ax.grid(True, alpha=0.25)

    r_ref = np.nanmax(recoil_ratio(data["ref"]))
    print(f"recoil/Laplace max (ref) = {r_ref:.2e}; t_c with recoil {tc['ref']:.4f}, "
          f"without {tc['recoil_off']:.4f}")

    fig.tight_layout()
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print("wrote", OUT)
    if args.copy_to:
        shutil.copy(OUT, args.copy_to / OUT.name)
        print("copied to", args.copy_to)


if __name__ == "__main__":
    main()
