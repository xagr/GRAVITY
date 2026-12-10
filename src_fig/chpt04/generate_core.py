"""Reproduce the original potential and polarization figures in Chapter 4.

Run from the repository root: python3 src_fig/chpt04/generate_core.py
Requires numpy, scipy, matplotlib and a TeX Live Fandol font.
These are formula-based illustrations, not observational data.
"""
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
import numpy as np
from scipy.special import wrightomega

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fig/chpt04"
OUT.mkdir(parents=True, exist_ok=True)
font = subprocess.check_output(["kpsewhich", "FandolSong-Regular.otf"], text=True).strip()
font_manager.fontManager.addfont(font)
plt.rcParams.update({
    "font.family": [font_manager.FontProperties(fname=font).get_name(), "DejaVu Serif"],
    "font.size": 10, "mathtext.fontset": "stix", "axes.unicode_minus": False,
    "axes.linewidth": 0.65, "lines.linewidth": 1.4,
    "xtick.direction": "in", "ytick.direction": "in",
    "pdf.fonttype": 3, "savefig.facecolor": "white",
})
BLUE, ORANGE, GREEN = "#245b83", "#b55d27", "#317368"


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT / (name + ".png"), dpi=170, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def black_hole_potentials():
    # M = 1; invert x = r + 2 log(r/2 - 1) using the real Wright omega.
    x = np.linspace(-15, 35, 2000)
    r = 2 * (1 + wrightomega(x / 2 - 1))
    F = 1 - 2 / r
    ell = 2
    lam = (ell - 1) * (ell + 2) / 2
    scalar = F * (ell * (ell + 1) / r**2 + 2 / r**3)
    odd = F * (ell * (ell + 1) / r**2 - 6 / r**3)
    even = 2 * F / (r**3 * (lam * r + 3)**2) * (
        lam**2 * (lam + 1) * r**3 + 3 * lam**2 * r**2 + 9 * lam * r + 9)
    assert np.max(np.abs(r + 2 * np.log(r / 2 - 1) - x)) < 1e-10
    assert np.all(odd > 0) and np.all(even > 0)
    fig, ax = plt.subplots(figsize=(5.0, 2.55))
    ax.plot(x, scalar, color=GREEN, ls=":", label=r"标量 $V_2^{(0)}$")
    ax.plot(x, odd, color=BLUE, label=r"奇型 $V_{\rm o}$")
    ax.plot(x, even, color=ORANGE, ls="--", label=r"偶型 $V_{\rm e}$")
    ax.axvline(3 + 2 * np.log(0.5), color="0.65", lw=0.7, ls=":")
    ax.text(4.5, 0.225, r"$r=3M$", color="0.4", fontsize=9)
    ax.set(xlim=(-15, 35), ylim=(0, .265), xlabel=r"$r_*/M$", ylabel=r"$M^2 V$  ($\ell=2$)")
    ax.text(0.02, .09, r"视界 $\leftarrow$", transform=ax.transAxes, fontsize=9)
    ax.text(.79, .09, r"$\rightarrow$ 远区", transform=ax.transAxes, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "black-hole-potentials")


def polarization_patterns():
    # Flat-sky E field from psi = exp[-(x^2+y^2)/2]:
    # Q = (d_xx-d_yy)psi, U = 2 d_xy psi.
    # Rotating each polarization segment by pi/4 maps (Q,U) to (-U,Q), a pure B field.
    segments = []
    for radius, count in [(0.55, 8), (1.0, 12), (1.5, 16), (2.0, 20)]:
        for angle in np.arange(count) * (2 * np.pi / count):
            x, y = radius * np.cos(angle), radius * np.sin(angle)
            q = (x*x-y*y) * np.exp(-radius**2/2)
            u = 2*x*y * np.exp(-radius**2/2)
            segments.append((x, y, q, u))
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.4))
    for ax, turn, color, title in zip(axes, [0, np.pi/4], [BLUE, ORANGE], [r"$E$ 型", r"$B$ 型"]):
        lines = []
        for x, y, q, u in segments:
            theta = .5 * np.arctan2(u, q) + turn
            half = .23 * np.hypot(q, u)
            dx, dy = half * np.cos(theta), half * np.sin(theta)
            lines.append([(x-dx, y-dy), (x+dx, y+dy)])
        ax.add_collection(LineCollection(lines, colors=color, linewidths=1.5))
        ax.plot(0, 0, ".", color="0.45", ms=3)
        ax.set(xlim=(-2.28, 2.28), ylim=(-2.28, 2.28), aspect="equal")
        ax.set_title(title, fontsize=11, pad=2)
        ax.axis("off")
    fig.subplots_adjust(wspace=.12, bottom=.02, top=.88, left=.02, right=.98)
    save(fig, "cmb-eb-patterns")


if __name__ == "__main__":
    black_hole_potentials()
    polarization_patterns()
