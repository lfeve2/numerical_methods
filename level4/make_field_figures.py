#!/usr/bin/env python3
"""Field figures for the Level 4 presentation, made from the Basilisk VTU snapshots.

The VTU files are ASCII unstructured grids of axis-aligned square cells (one
value per line), so they are parsed directly with numpy and painted onto a
uniform grid at the finest cell size. The interface is the f = 0.5 contour of
that grid (f is the liquid volume fraction: 1 in the liquid, 0 in the vapour).

Figures written to level4/plots/ (and copied to the presentation folder with
--copy-to):
  field01_level3_recap.png        Level 3 reference (Ga 50, Ja 0.6) snapshots
  field02_domain_sketch.png       Level 4 domain and boundary conditions (sketch)
  frames_lvl4_ref/frame_NNNN.png  movie of the rising reference bubble (T field + interface)
  field03_Ja_snapshots.png        Level 4, Ja = 0.2 / 0.6 / 1.5: T field + interface history

Usage: python3 make_field_figures.py [--copy-to DIR]
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
L4_OUT = HERE / "output"
L3_OUT = ROOT / "level3" / "output"
PLOTS = HERE / "plots"
SNAP_DT = 0.1           # both levels write one VTU every 0.1
T_CMAP = "inferno"
T_MAX = 1.05
MOVIE_X, MOVIE_Y = (-1.5, 1.5), (5.0, 10.0)   # window of the rising-bubble movie

plt.rcParams.update({"font.size": 11, "mathtext.fontset": "cm"})


# ---------------------------------------------------------------- VTU reading
_ARRAY_RE = re.compile(r'<DataArray[^>]*Name="([^"]+)"[^>]*>(.*?)</DataArray>', re.S)
_POINTS_RE = re.compile(r"<Points>\s*<DataArray[^>]*>(.*?)</DataArray>", re.S)


def read_vtu(path: Path) -> dict[str, np.ndarray]:
    """Return cell centres (xc, yc), cell size h and every cell array."""
    text = path.read_text()
    pts = np.array(_POINTS_RE.search(text).group(1).split(), dtype=float).reshape(-1, 3)
    arrays = {name: body for name, body in _ARRAY_RE.findall(text)}
    conn = np.array(arrays["connectivity"].split(), dtype=np.int64).reshape(-1, 4)
    quad = pts[conn, :2]                       # (ncells, 4, 2)
    lo, hi = quad.min(axis=1), quad.max(axis=1)
    out = {"xc": 0.5 * (lo[:, 0] + hi[:, 0]), "yc": 0.5 * (lo[:, 1] + hi[:, 1]),
           "h": hi[:, 0] - lo[:, 0]}
    n = len(conn)
    for name, body in arrays.items():
        if name in ("connectivity", "offsets", "types"):
            continue
        vals = np.array(body.split(), dtype=float)
        out[name] = vals.reshape(n, -1)[:, 0] if vals.size != n else vals
    return out


def raster(cells: dict, name: str, xlim, ylim, dx: float):
    """Paint each cell's value onto a uniform grid of spacing dx (cell centres)."""
    nx = int(round((xlim[1] - xlim[0]) / dx))
    ny = int(round((ylim[1] - ylim[0]) / dx))
    img = np.full((ny, nx), np.nan)
    order = np.argsort(-cells["h"])           # coarse first, fine cells on top
    for k in order:
        h = cells["h"][k]
        x0, y0 = cells["xc"][k] - h / 2, cells["yc"][k] - h / 2
        i0 = int(np.floor((x0 - xlim[0]) / dx + 1e-9)); i1 = int(np.ceil((x0 + h - xlim[0]) / dx - 1e-9))
        j0 = int(np.floor((y0 - ylim[0]) / dx + 1e-9)); j1 = int(np.ceil((y0 + h - ylim[0]) / dx - 1e-9))
        if i1 <= 0 or j1 <= 0 or i0 >= nx or j0 >= ny:
            continue
        img[max(j0, 0):min(j1, ny), max(i0, 0):min(i1, nx)] = cells[name][k]
    x = xlim[0] + dx * (np.arange(nx) + 0.5)
    y = ylim[0] + dx * (np.arange(ny) + 0.5)
    return x, y, img


def snapshot(case_dir: Path, t: float) -> dict:
    step = int(round(t / SNAP_DT))
    path = case_dir / f"bubble_{step:04d}.vtu"
    if not path.exists():
        raise FileNotFoundError(path)
    return read_vtu(path)


def bubble_centroid(cells: dict) -> tuple[float, float, float]:
    """Vapour-area-weighted centroid and equivalent radius (2D)."""
    w = (1.0 - cells["f"]) * cells["h"] ** 2
    a = w.sum()
    if a <= 0:
        return np.nan, np.nan, 0.0
    return (w * cells["xc"]).sum() / a, (w * cells["yc"]).sum() / a, np.sqrt(a / np.pi)


def collapse_time(case: str) -> float:
    for line in (L4_OUT / "case_summary.csv").read_text().splitlines()[1:]:
        cols = line.split(",")
        if cols[0] == case:
            return float(cols[2])
    raise KeyError(case)


# ------------------------------------------------------------ figure 1: L3 recap
def fig_level3_recap() -> Path:
    case = L3_OUT / "Ga_50"            # Level 3 reference: Ga 50, Ja 0.6, Bo 4, LEVEL 9
    times = [0.0, 2.0, 4.0, 6.0, 8.0, 12.0]
    xlim, ylim, dx = (-1.25, 1.25), (1.5, 9.5), 32 / 2 ** 10
    fig, axes = plt.subplots(1, len(times), figsize=(9.6, 3.9), sharey=True,
                             gridspec_kw={"wspace": 0.06})
    for ax, t in zip(axes, times):
        c = snapshot(case, t)
        x, y, T = raster(c, "T", xlim, ylim, dx)
        _, _, f = raster(c, "f", xlim, ylim, dx)
        im = ax.imshow(T, origin="lower", extent=(*xlim, *ylim), cmap=T_CMAP,
                       vmin=0, vmax=T_MAX, interpolation="bilinear")
        ax.contour(x, y, f, levels=[0.5], colors="cyan", linewidths=1.2)
        _, _, r = bubble_centroid(c)
        ax.set_title(rf"$t={t:g}$" + "\n" + rf"$R/R_0={r / 0.5:.2f}$", fontsize=11)
        ax.set_xlabel(r"$x/D$")
        ax.set_xticks([-1, 0, 1])
        ax.set_aspect("equal")
    axes[0].set_ylabel(r"$y/D$")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cb.set_label(r"$T^*$")
    out = PLOTS / "field01_level3_recap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------- figure 2: domain sketch
def fig_domain_sketch() -> Path:
    fig = plt.figure(figsize=(4.4, 4.6))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.add_patch(Rectangle((-16, 0), 32, 32, fill=True, fc="#dbe9f6", ec="k", lw=1.5))
    ax.plot([-16, 16], [32, 32], color="#d62728", lw=3)
    ax.add_patch(Circle((0, 6), 0.5, fc="white", ec="k", lw=1.0))
    ax.add_patch(Rectangle((MOVIE_X[0], MOVIE_Y[0]), MOVIE_X[1] - MOVIE_X[0], MOVIE_Y[1] - MOVIE_Y[0],
                           fill=False, ec="#d62728", lw=1.0, ls="--"))
    ax.text(MOVIE_X[1] + 0.6, MOVIE_Y[0] + 0.3, "movie\nwindow", color="#d62728", fontsize=9, va="bottom")
    ax.text(0, 33.0, "open top: $p=0$, $\\partial_n u_n=0$", ha="center", va="bottom",
            color="#d62728", fontsize=10)
    ax.text(-16.8, 16, "free-slip wall", rotation=90, ha="right", va="center", fontsize=10)
    ax.text(16.6, 16, "free-slip wall", rotation=-90, ha="left", va="center", fontsize=10)
    ax.text(0, -0.8, "free-slip wall (closed bottom)", ha="center", va="top", fontsize=10)
    ax.add_patch(FancyArrowPatch((11, 24), (11, 18), arrowstyle="-|>", mutation_scale=18, lw=1.8, color="k"))
    ax.text(11.8, 21, r"$\mathbf{g}$", fontsize=14, va="center")
    ax.text(0, 20, "cold liquid  $T^*=0$\n$\\rho_l/\\rho_v=1000,\\ \\mu_l/\\mu_v=100$",
            ha="center", va="center", fontsize=10)
    ax.annotate("vapour bubble\n$D=1$, $y_0=6$", xy=(-0.6, 6.5), xytext=(-13, 10),
                fontsize=10, arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.annotate("", xy=(-16, -3.2), xytext=(16, -3.2),
                arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax.text(0, -3.6, "$L_0=32\\,D$", ha="center", va="top", fontsize=10)
    ax.set_xlim(-19, 19); ax.set_ylim(-5.5, 35.5); ax.set_aspect("equal"); ax.axis("off")

    out = PLOTS / "field02_domain_sketch.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------------ figure 3: Ja snapshots
def fig_ja_snapshots() -> Path:
    cases = [("Ja_low", 0.2), ("ref", 0.6), ("Ja_high", 1.5)]
    xlim, ylim, dx = (-2.0, 2.0), (5.0, 17.5), 32 / 2 ** 11
    fracs = [0.0, 0.25, 0.5, 0.75, 0.95]
    colors = ["#ffffff", "#7fdbff", "#00e676", "#ffd600", "#ff4081"]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 7.4), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    for ax, (case, ja) in zip(axes, cases):
        tc = collapse_time(case)
        t_bg = round(0.75 * tc / SNAP_DT) * SNAP_DT
        c = snapshot(L4_OUT / case, t_bg)
        x, y, T = raster(c, "T", xlim, ylim, dx)
        im = ax.imshow(T, origin="lower", extent=(*xlim, *ylim), cmap=T_CMAP, vmin=0,
                       vmax=T_MAX, interpolation="bilinear")
        for fr, col in zip(fracs, colors):
            t = max(round(fr * tc / SNAP_DT) * SNAP_DT, SNAP_DT)
            cf = snapshot(L4_OUT / case, t)
            xf, yf, f = raster(cf, "f", xlim, ylim, dx)
            ax.contour(xf, yf, f, levels=[0.5], colors=[col], linewidths=1.3)
        ax.axhline(6.0, color="w", lw=0.6, ls=":")
        ax.set_title(rf"$Ja={ja:g}$" + "\n" + rf"$t_c={tc:.1f}$, $T^*$ at $t={t_bg:.1f}$",
                     fontsize=10.5)
        ax.set_xlabel(r"$x/D$")
        ax.set_xticks([-1, 0, 1])
        ax.set_aspect("equal")
    axes[0].set_ylabel(r"$y/D$")
    handles = [plt.Line2D([], [], color=col, lw=2.2) for col in colors]
    labels = [rf"${fr:g}\,t_c$" if fr else r"$t=0.1$" for fr in fracs]
    fig.legend(handles, labels, loc="lower center", ncol=len(fracs), fontsize=9.5,
               title="interface ($f=0.5$) at", title_fontsize=9.5, frameon=True,
               facecolor="#333333", labelcolor="w",
               bbox_to_anchor=(0.45, -0.035))
    cb = fig.colorbar(im, ax=axes, fraction=0.04, pad=0.02, shrink=0.75)
    cb.set_label(r"$T^*$")
    out = PLOTS / "field03_Ja_snapshots.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# ------------------------------------------------- movie frames: rising bubble
def movie_frames(case: str = "ref", out_dir: Path | None = None) -> Path:
    """One PNG per VTU snapshot (every 0.1) of the case, fixed window MOVIE_X x MOVIE_Y:
    temperature field + interface, for \\animategraphics in the slides."""
    out_dir = out_dir or PLOTS / f"frames_lvl4_{case}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()
    files = sorted((L4_OUT / case).glob("bubble_*.vtu"))
    dx = 32 / 2 ** 11
    n = 0
    for path in files:
        t = int(path.stem.split("_")[1]) * SNAP_DT
        try:
            c = read_vtu(path)
        except Exception as err:          # a truncated file is skipped, not fatal
            print("  skip", path.name, err)
            continue
        x, y, T = raster(c, "T", MOVIE_X, MOVIE_Y, dx)
        _, _, f = raster(c, "f", MOVIE_X, MOVIE_Y, dx)
        fig, ax = plt.subplots(figsize=(3.3, 4.9))
        im = ax.imshow(T, origin="lower", extent=(*MOVIE_X, *MOVIE_Y), cmap=T_CMAP,
                       vmin=0, vmax=T_MAX, interpolation="bilinear")
        if np.nanmin(f) < 0.5:
            ax.contour(x, y, f, levels=[0.5], colors="cyan", linewidths=1.3)
        _, _, r = bubble_centroid(c)
        ax.set_title(rf"$t={t:.1f}$,   $R/R_0={min(r / 0.5, 1.0):.2f}$", fontsize=11)
        ax.set_xlabel(r"$x/D$"); ax.set_ylabel(r"$y/D$")
        ax.set_xticks([-1, 0, 1])
        cb = fig.colorbar(im, ax=ax, fraction=0.08, pad=0.03)
        cb.set_label(r"$T^*$")
        fig.savefig(out_dir / f"frame_{n:04d}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        n += 1
    print(f"wrote {n} frames to {out_dir} (frame_0000 ... frame_{n - 1:04d})")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--copy-to", type=Path, default=None,
                    help="also copy the figures into this folder (e.g. the presentation's figure folder)")
    ap.add_argument("--only", nargs="*", default=None, help="subset: l3 domain ja movie")
    args = ap.parse_args()
    PLOTS.mkdir(exist_ok=True)
    makers = {"l3": fig_level3_recap, "domain": fig_domain_sketch, "ja": fig_ja_snapshots}
    if not args.only or "movie" in args.only:
        frames = movie_frames("ref")
        if args.copy_to:
            dest = args.copy_to / frames.name
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(frames, dest)
            print("  copied to", dest)
    for key, make in makers.items():
        if args.only and key not in args.only:
            continue
        out = make()
        print("wrote", out)
        if args.copy_to:
            shutil.copy2(out, args.copy_to / out.name)
            print("  copied to", args.copy_to / out.name)


if __name__ == "__main__":
    main()
