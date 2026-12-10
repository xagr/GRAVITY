#!/usr/bin/env python3
"""Compute two original vector figures for chapter 2.

Run from any directory: python3 src_fig/chpt02/binary-kerr-orbits.py
Dependencies: numpy, scipy, matplotlib (no external data).

The subjects are suggested by Frolov & Zelnikov, Introduction to Black Hole
Physics, Figs. 1.2 and 8.8. Curves are computed from the equations in chpt02.tex,
not traced from those illustrations. Distances in the Roche plot are in units
of the binary separation; GM_total = separation = angular speed = 1.
The Kerr plot uses M = 1, Q = 0 and Boyer--Lindquist coordinate radii.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import brentq


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fig" / "chpt02"
BLUE = "#24588A"
ORANGE = "#C87827"
GRAY = "#777777"


def configure_style() -> None:
    # STHeiti has TrueType outlines and embeds reliably as a subset in PDF.
    # Prefer installed Noto on non-macOS machines; no path to a user font cache.
    candidates = [
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/arphic/uming.ttc"),
    ]
    for path in candidates:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            chinese = font_manager.FontProperties(fname=str(path)).get_name()
            break
    else:
        raise RuntimeError("Install a Chinese font and add its path to candidates.")
    plt.rcParams.update(
        {
            "font.family": [chinese, "DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.3,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


# M1 / M2 = 1/2. The less massive star is at the left.
M1, M2 = 1 / 3, 2 / 3
X1, X2 = -M2, M1


def roche_potential(x, y):
    r1 = np.hypot(np.asarray(x) - X1, y)
    r2 = np.hypot(np.asarray(x) - X2, y)
    return -M1 / r1 - M2 / r2 - 0.5 * (np.asarray(x) ** 2 + np.asarray(y) ** 2)


def roche_gradient(x, y):
    r1, r2 = np.hypot(x - X1, y), np.hypot(x - X2, y)
    return np.array(
        [M1 * (x - X1) / r1**3 + M2 * (x - X2) / r2**3 - x,
         M1 * y / r1**3 + M2 * y / r2**3 - y]
    )


def lobe_boundary(star_x: float, l1: float, potential: float):
    # Each lobe is star-shaped about its own point mass. The distance to L1
    # bounds its radius for this chosen mass ratio. On the line toward L1 the
    # potential merely touches its critical value, so assign that double root
    # explicitly rather than relying on a sign-changing root bracket.
    theta = np.linspace(0, 2 * np.pi, 1201)
    bound = abs(l1 - star_x)
    radii = []
    for t in theta:
        cosine, sine = np.cos(t), np.sin(t)
        if abs(sine) < 1e-12 and cosine * (l1 - star_x) > 0:
            radii.append(bound)
            continue
        f = lambda r: float(roche_potential(star_x + r * cosine, r * sine) - potential)
        assert f(bound) > -1e-12, (star_x, t, f(bound))
        radii.append(brentq(f, 1e-8, bound, xtol=1e-13))
    radii = np.array(radii)
    return star_x + radii * np.cos(theta), radii * np.sin(theta)


def draw_roche() -> dict:
    l1 = brentq(lambda x: roche_gradient(x, 0)[0], X1 + 1e-7, X2 - 1e-7)
    # L2 is beyond the less massive component; L3 beyond the more massive one.
    l2 = brentq(lambda x: roche_gradient(x, 0)[0], -2, X1 - 1e-7)
    l3 = brentq(lambda x: roche_gradient(x, 0)[0], X2 + 1e-7, 2)
    lagrange = np.array([[l1, 0], [l2, 0], [l3, 0],
                         [(X1 + X2) / 2, np.sqrt(3) / 2],
                         [(X1 + X2) / 2, -np.sqrt(3) / 2]])
    critical = float(roche_potential(l1, 0))
    lobe1 = lobe_boundary(X1, l1, critical)
    lobe2 = lobe_boundary(X2, l1, critical)

    fig, ax = plt.subplots(figsize=(5.7, 4.15))
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.12, top=0.93)
    x = np.linspace(-1.56, 1.41, 1201)
    y = np.linspace(-1.08, 1.08, 901)
    xx, yy = np.meshgrid(x, y)
    value = roche_potential(xx, yy)
    ax.contour(xx, yy, value, levels=[-2.8, -2.35, -2.12, -1.90, -1.73, -1.55, -1.43],
               colors="#B0B0B0", linewidths=0.55)
    for boundary, color in [(lobe1, BLUE), (lobe2, ORANGE)]:
        ax.fill(*boundary, color=color, alpha=0.11, zorder=2)
        ax.plot(*boundary, color=color, lw=1.8, zorder=3)
    ax.plot([X1, X2], [0, 0], color="#777777", lw=0.6, ls=(0, (3, 3)), zorder=2)
    ax.scatter([X1, X2], [0, 0], s=[35, 52], color=[BLUE, ORANGE], zorder=5)
    ax.text(X1, -0.13, "$M_1$", color=BLUE, ha="center", va="top", fontsize=11)
    ax.text(X2, -0.13, "$M_2$", color=ORANGE, ha="center", va="top", fontsize=11)
    ax.scatter(lagrange[:, 0], lagrange[:, 1], s=14, c="#222222", zorder=6)
    for i, (xp, yp) in enumerate(lagrange, 1):
        dy = -0.09 if i == 5 else 0.08
        ax.text(xp, yp + dy, f"$L_{i}$", ha="center", va="top" if i == 5 else "bottom",
                fontsize=10.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
    ax.text(0.01, 1.035, "$M_1/M_2=1/2$", transform=ax.transAxes, va="bottom", fontsize=10.5)
    ax.text(0.99, 1.035, "彩色边界：过 $L_1$ 的临界等势线", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9.4)
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), xlabel="$x/a$", ylabel="$y/a$")
    ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_aspect("equal")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.savefig(OUT / "roche-lobes.pdf", metadata={"Title": "Roche equipotential lobes, M1/M2=1/2"})
    plt.close(fig)

    residual = max(float(np.max(np.abs(roche_potential(*b) - critical))) for b in [lobe1, lobe2])
    gradient = max(float(np.linalg.norm(roche_gradient(*point))) for point in lagrange)
    assert residual < 1e-10 and gradient < 1e-10
    return {"mass_ratio": 0.5, "star_x": [X1, X2],
            "lagrange_points": {f"L{i}": list(v) for i, v in enumerate(lagrange, 1)},
            "critical_potential": critical, "max_lobe_equipotential_residual": residual,
            "max_lagrange_gradient_norm": gradient}


def kerr_radii(spin, direction):
    spin = np.asarray(spin)
    horizon = 1 + np.sqrt(np.maximum(0, 1 - spin**2))
    photon = 2 * (1 + np.cos(2 * np.arccos(-direction * spin) / 3))
    bound = 2 - direction * spin + 2 * np.sqrt(1 - direction * spin)
    z1 = 1 + np.cbrt(1 - spin**2) * (np.cbrt(1 + spin) + np.cbrt(1 - spin))
    z2 = np.sqrt(3 * spin**2 + z1**2)
    isco = 3 + z2 - direction * np.sqrt(np.maximum(0, (3 - z1) * (3 + z1 + 2 * z2)))
    return horizon, photon, bound, isco


def draw_kerr() -> dict:
    # Dense near a/M=1, where the prograde coordinate limits approach r/M=1
    # with different fractional powers; no interpolation across a coarse grid.
    spin = np.unique(np.r_[np.linspace(0, 0.98, 800), 1 - np.geomspace(1e-10, 0.02, 800), 1.0])
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 3.65), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.15, top=0.77, wspace=0.14)
    styles = [
        {"color": "#222222", "lw": 1.2, "ls": "-"},
        {"color": GRAY, "lw": 1.5, "ls": (0, (1.5, 2))},
        {"color": ORANGE, "lw": 1.6, "ls": (0, (5, 2.5))},
        {"color": BLUE, "lw": 1.8, "ls": "-"},
    ]
    for ax, direction, title in zip(axes, [1, -1], ["顺行（$s=+1$）", "逆行（$s=-1$）"]):
        curves = kerr_radii(spin, direction)
        ax.fill_between(spin, 0.8, curves[0], facecolor="#E6E6E6", linewidth=0)
        for curve, style in zip(curves, styles):
            ax.plot(spin, curve, **style)
        ax.set(xlim=(0, 1.02), ylim=(0.8, 9.45), xlabel="$a/M$")
        ax.set_title(title, pad=8)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "0.25", "0.5", "0.75", "1"])
        ax.set_yticks([1, 2, 3, 4, 6, 9])
        ax.grid(axis="y", color="#ECECEC", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for lower, upper in zip(curves[:-1], curves[1:]):
            assert np.min(upper - lower) > -1e-10
    axes[0].set_ylabel("$r/M$")
    labels = ["事件视界 $r_+$", "光子圆轨道 $r_{\mathrm{ph}}$",
              "边际束缚轨道 $r_{\mathrm{mb}}$", "最内稳定轨道 $r_{\mathrm{ms}}$（ISCO）"]
    fig.legend([Line2D([], [], **style) for style in styles], labels, loc="upper center",
               bbox_to_anchor=(0.52, 1.005), ncol=2, frameon=False,
               handlelength=2.6, columnspacing=1.2, labelspacing=0.7)
    fig.savefig(OUT / "kerr-orbit-radii.pdf", metadata={"Title": "Kerr critical coordinate radii"})
    plt.close(fig)

    checks = {}
    for direction, name in [(1, "prograde"), (-1, "retrograde")]:
        h, ph, mb, ms = kerr_radii(spin, direction)
        residuals = {
            "photon": float(np.max(np.abs(ph**1.5 - 3 * np.sqrt(ph) + 2 * direction * spin))),
            "marginally_bound": float(np.max(np.abs(mb**2 - 4 * mb + 4 * direction * spin * np.sqrt(mb) - spin**2))),
            "isco": float(np.max(np.abs(ms**2 - 6 * ms + 8 * direction * spin * np.sqrt(ms) - 3 * spin**2))),
        }
        assert max(residuals.values()) < 1e-10
        zero = np.array(kerr_radii(0.0, direction))
        extreme = np.array(kerr_radii(1.0, direction))
        assert np.allclose(zero, [2, 3, 4, 6], atol=1e-12)
        expected = [1, 1, 1, 1] if direction == 1 else [1, 4, 3 + 2 * np.sqrt(2), 9]
        assert np.allclose(extreme, expected, atol=1e-12)
        assert all(np.all(direction * np.diff(curve) <= 1e-10) for curve in [ph, mb, ms])
        checks[name] = {"spin_0_horizon_photon_bound_isco": zero.tolist(),
                        "spin_1_horizon_photon_bound_isco": extreme.tolist(),
                        "max_equation_residuals": residuals}
    return checks


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure_style()
    checks = {"roche": draw_roche(), "kerr": draw_kerr()}
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print("Wrote fig/chpt02/roche-lobes.pdf and fig/chpt02/kerr-orbit-radii.pdf")
    print("All equipotential, stationary-point and Kerr limit checks passed.")


if __name__ == "__main__":
    main()
