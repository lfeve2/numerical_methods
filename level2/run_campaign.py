from pathlib import Path
import os
import re
import subprocess
import shutil

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

# Configuration globale du style graphique
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.autolayout": True,
    "lines.linewidth": 2.0,
})

CURRENT_DIR = Path(__file__).resolve().parent
C_SRC = CURRENT_DIR / "code" / "level2_thermal.c"
EXEC_DIR = CURRENT_DIR / "bin"
EXEC = EXEC_DIR / "level2_thermal"
BASE_OUTDIR = CURRENT_DIR / "output" / "doe_lvl2"
LOG_DIR = CURRENT_DIR / "logs"
PLOTS_DIR = CURRENT_DIR / "plots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
EXEC_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
BASE_OUTDIR.mkdir(parents=True, exist_ok=True)

# Plan d'expériences complet
EXPERIMENTS = [
    # 1. Balayage en Bond (Ga=50, Pr=1.0)
    {"name": "Bo_0.25", "Ga": 50.0, "Bo": 0.25, "Pr": 1.0, "level": 9},
    {"name": "Bo_0.5",  "Ga": 50.0, "Bo": 0.5,  "Pr": 1.0, "level": 9},
    {"name": "Bo_1.0",  "Ga": 50.0, "Bo": 1.0,  "Pr": 1.0, "level": 9},
    {"name": "Bo_2.0",  "Ga": 50.0, "Bo": 2.0,  "Pr": 1.0, "level": 9},
    {"name": "Bo_4.0",  "Ga": 50.0, "Bo": 4.0,  "Pr": 1.0, "level": 9},
    {"name": "Bo_6.0",  "Ga": 50.0, "Bo": 6.0,  "Pr": 1.0, "level": 9},
    {"name": "Bo_8.0",  "Ga": 50.0, "Bo": 8.0,  "Pr": 1.0, "level": 9},
    {"name": "Bo_12.0", "Ga": 50.0, "Bo": 12.0, "Pr": 1.0, "level": 9},
    {"name": "Bo_16.0", "Ga": 50.0, "Bo": 16.0, "Pr": 1.0, "level": 9},
    {"name": "Bo_20.0", "Ga": 50.0, "Bo": 20.0, "Pr": 1.0, "level": 9},
    {"name": "Bo_25.0", "Ga": 50.0, "Bo": 25.0, "Pr": 1.0, "level": 9},
    # 2. Balayage thermique complet en Prandtl (Ga=50, Bo=4.0)
    {"name": "Pr_0.2",  "Ga": 50.0, "Bo": 4.0,  "Pr": 0.2, "level": 9},
    {"name": "Pr_0.35", "Ga": 50.0, "Bo": 4.0,  "Pr": 0.35, "level": 9},
    {"name": "Pr_0.5",  "Ga": 50.0, "Bo": 4.0,  "Pr": 0.5, "level": 9},
    {"name": "Pr_1.0",  "Ga": 50.0, "Bo": 4.0,  "Pr": 1.0, "level": 9},
    {"name": "Pr_1.8",  "Ga": 50.0, "Bo": 4.0,  "Pr": 1.8, "level": 9},
    {"name": "Pr_2.5",  "Ga": 50.0, "Bo": 4.0,  "Pr": 2.5, "level": 9},
    {"name": "Pr_5.0",  "Ga": 50.0, "Bo": 4.0,  "Pr": 5.0, "level": 9},
]

if not C_SRC.exists():
    raise FileNotFoundError(f"Fichier source Basilisk introuvable : {C_SRC}")

print("--- Compilation Level 2 Basilisk Solver ---")
compile_proc = subprocess.run(
    ["qcc", "-O2", "-Wall", "-disable-dimensions", "level2_thermal.c", "-o", str(EXEC.resolve()), "-lm"],
    capture_output=True,
    text=True,
    cwd=CURRENT_DIR / "code",
)
if compile_proc.returncode != 0:
    print("[ERREUR] Échec de la compilation :\n", compile_proc.stderr)
    raise SystemExit(1)

# Compatibilité : réutilise le log Bo_4.0 pour Pr_1.0 si déjà calculé
if (LOG_DIR / "Bo_4.0.log").exists() and not (LOG_DIR / "Pr_1.0.log").exists():
    shutil.copy(LOG_DIR / "Bo_4.0.log", LOG_DIR / "Pr_1.0.log")

results = {}
pattern = re.compile(
    r"t=\s*([\d\.\+\-eE]+)\s*\|\s*Aire=\s*([\d\.\+\-eE]+)\s*\|\s*Pos_y=\s*([\d\.\+\-eE]+)\s*\|\s*Vel_y=\s*([\d\.\+\-eE]+)\s*\|\s*Re=\s*([\d\.\+\-eE]+)\s*\|\s*Chi=\s*([\d\.\+\-eE]+)\s*\|\s*T_b=\s*([\d\.\+\-eE]+)\s*\|\s*Pe=\s*([\d\.\+\-eE]+)\s*\|\s*Nu=\s*([\d\.\+\-eE]+)\s*\|\s*Vort=\s*([\d\.\+\-eE]+)"
)

for exp in EXPERIMENTS:
    name = exp["name"]
    ga, bo, pr, lvl = exp["Ga"], exp["Bo"], exp["Pr"], exp["level"]
    case_vtu_dir = BASE_OUTDIR / name
    case_vtu_dir.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{name}.log"

    if not log_file.exists() or log_file.stat().st_size == 0:
        print(f"\n>>> Exécution : {name:<8} (Ga={ga}, Bo={bo}, Pr={pr}, Level={lvl})...")
        with open(log_file, "w") as fp:
            subprocess.run(
                [str(EXEC), str(lvl), str(ga), str(bo), str(pr), name],
                stderr=fp,
                check=True,
                cwd=CURRENT_DIR,
            )
    else:
        print(f"[CACHE] Log existant pour {name}, réutilisation directe.")

    t_l, v_l, chi_l, tb_l, pe_l, nu_l = [], [], [], [], [], []
    with open(log_file, "r") as fp:
        for line in fp:
            m = pattern.search(line)
            if m:
                t, _, _, v, _, chi, tb, pe, nu, _ = map(float, m.groups())
                t_l.append(t)
                v_l.append(v)
                chi_l.append(chi)
                tb_l.append(tb)
                pe_l.append(pe)
                nu_l.append(nu)

    results[name] = {
        "Ga": ga, "Bo": bo, "Pr": pr,
        "t": np.array(t_l), "v": np.array(v_l),
        "Chi": np.array(chi_l), "Tb": np.array(tb_l),
        "Pe": np.array(pe_l), "Nu": np.array(nu_l),
    }

print("\n--- Génération des figures post-traitées ---")

# ==============================================================================
# 1. Aspect Ratio avec Fit 2D vs Wellek 3D
# ==============================================================================
bo_cases = [e["name"] for e in EXPERIMENTS if e["name"].startswith("Bo_")]
bo_vals = []
chi_vals = []

for c in bo_cases:
    d = results[c]
    mask = (d["t"] >= 5.0) & (d["t"] <= 8.0)
    if np.any(mask):
        bo_vals.append(results[c]["Bo"])
        chi_vals.append(float(np.median(d["Chi"][mask])))

bo_vals = np.array(bo_vals)
chi_vals = np.array(chi_vals)

def model_fit(bo, c, p):
    return 1.0 + c * (bo ** p)

fit_mask = bo_vals <= 12.0
popt, _ = curve_fit(model_fit, bo_vals[fit_mask], chi_vals[fit_mask], p0=[0.5, 0.75])

plt.figure(figsize=(6.2, 4.6))
plt.plot(bo_vals, chi_vals, "o", color="darkblue", markersize=7, label=r"Basilisk (2D Moments, $t^* \in [5, 8]$)")

bo_dense = np.linspace(0.2, 26.0, 250)
bo_fit_range = np.linspace(0.2, 12.0, 100)

plt.plot(bo_dense, 1.0 + 0.163 * (bo_dense ** 0.757), "--", color="red", label="Wellek et al. (1966) - 3D")
plt.plot(bo_fit_range, model_fit(bo_fit_range, *popt), "-", color="navy",
         label=rf"Fit 2D ($Bo \leq 12$): $\chi = 1 + {popt[0]:.2f}Bo^{{{popt[1]:.2f}}}$")

plt.xlabel(r"Bond number $Bo = \rho_l g D^2 / \sigma$")
plt.ylabel(r"Equilibrium aspect ratio $\chi = \sqrt{M_{xx}/M_{yy}}$")
plt.title(r"Bubble Flattening Law ($Ga = 50$)")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "lvl1_aspect_ratio.png", dpi=300)
plt.close()
print("[OK] Sauvegardé : 'lvl1_aspect_ratio.png'")

# ==============================================================================
# 2. Cinétique de refroidissement pour TOUS les Prandtl disponibles
# ==============================================================================
pr_cases = sorted([e["name"] for e in EXPERIMENTS if e["name"].startswith("Pr_")],
                  key=lambda x: results[x]["Pr"])

colors = plt.cm.viridis(np.linspace(0.1, 0.95, len(pr_cases)))

plt.figure(figsize=(6.4, 4.8))
for name, col in zip(pr_cases, colors):
    d = results[name]
    mask = d["t"] <= 17.0
    pr_val = results[name]["Pr"]
    plt.plot(d["t"][mask], d["Tb"][mask], label=f"Pr = {pr_val}", color=col)

plt.xlabel(r"Dimensionless time $t^* = t\sqrt{g/D}$")
plt.ylabel(r"Core temperature $\langle T_b \rangle$")
plt.title("Cooling Kinetics of the Hot Bubble")
plt.xlim(0, 17.0)
plt.ylim(0, 1.0)
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend(ncol=2, frameon=True)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "lvl2_cooling.png", dpi=300)
plt.close()
print("[OK] Sauvegardé : 'lvl2_cooling.png'")

# ==============================================================================
# 3. Isolation par couche limite thermique : T_b(t*=17) vs Pr
# ==============================================================================
pr_vals = [results[c]["Pr"] for c in pr_cases]
tb_finals = []

for c in pr_cases:
    d = results[c]
    idx = np.argmin(np.abs(d["t"] - 17.0))
    tb_finals.append(d["Tb"][idx])

plt.figure(figsize=(6.2, 4.6))
plt.plot(pr_vals, tb_finals, "s-", color="crimson", markersize=7)
plt.xscale("log")
plt.xlabel(r"Prandtl number $Pr = \nu_l / \alpha_l$ (log scale)")
plt.ylabel(r"Core temperature $\langle T_b \rangle$ at $t^* = 17$")
plt.title(r"Boundary Layer Insulation ($\delta_T \propto Pr^{-1/2}$)")
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "lvl2_boundary_layer.png", dpi=300)
plt.close()
print("[OK] Sauvegardé : 'lvl2_boundary_layer.png'")

# ==============================================================================
# 4. Benchmark Nusselt interfacial vs Péclet avec régression log-log
# ==============================================================================
pe_vals = []
nu_vals = []

for c in pr_cases:
    d = results[c]
    mask = (d["t"] >= 5.0) & (d["t"] <= 8.0)
    if np.any(mask):
        pe_vals.append(float(np.median(d["Pe"][mask])))
        nu_vals.append(float(np.median(d["Nu"][mask])))

pe_vals = np.array(pe_vals)
nu_vals = np.array(nu_vals)


# Régression linéaire sur le régime haut Péclet (Pe >= 50)
high_pe_mask = pe_vals >= 50.0
log_pe = np.log(pe_vals[high_pe_mask])
log_nu = np.log(nu_vals[high_pe_mask])
slope, intercept = np.polyfit(log_pe, log_nu, 1)
pref_simu = np.exp(intercept)

plt.figure(figsize=(6.2, 4.6))
plt.plot(pe_vals, nu_vals, "D", color="forestgreen", markersize=7, label=r"Basilisk ($t^* \in [5, 8]$)")

pe_dense = np.linspace(np.min(pe_vals) * 0.7, np.max(pe_vals) * 1.3, 200)

# Courbe théorique 3D
nu_theory = (2.0 / np.sqrt(np.pi)) * np.sqrt(pe_dense)
plt.plot(pe_dense, nu_theory, "--", color="black", label=r"Theory: $Nu \approx \frac{2}{\sqrt{\pi}} Pe^{1/2}$")

# Fit sur les données Basilisk (haut Pe)
pe_fit_range = np.linspace(np.min(pe_vals[high_pe_mask]) * 0.9, np.max(pe_vals) * 1.1, 100)
nu_fit = pref_simu * (pe_fit_range ** slope)
plt.plot(pe_fit_range, nu_fit, "-", color="darkgreen",
         label=rf"Fit ($Pe \geq 50$): $Nu \propto Pe^{{{slope:.2f}}}$")

plt.xscale("log")
plt.yscale("log")
plt.xlabel(r"Péclet number $Pe = Re \cdot Pr$")
plt.ylabel(r"Mean interfacial Nusselt number $Nu$")
plt.title(r"Interfacial Heat Transfer Validation")
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.legend(frameon=True)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "lvl2_nusselt_benchmark.png", dpi=300)
plt.close()
print(f"[OK] Sauvegardé : 'lvl2_nusselt_benchmark.png' (Pente Nu = {slope:.2f})")