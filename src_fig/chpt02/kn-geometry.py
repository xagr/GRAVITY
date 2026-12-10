#!/usr/bin/env python3
"""Coordinate illustrations of KN horizons and the Penrose process.

Run from any directory with Python 3, NumPy, and Matplotlib.
The left panel is calculated from the KN metric in chpt/chpt02.tex.
Its content was selected with reference to P. T. Chrusciel, Geometry of
Black Holes, Fig. 4.6.1 (printed p. 179; local PDF p. 194). The right panel
illustrates the energy bookkeeping in the chapter's Penrose-process section;
see also Frolov and Zelnikov, Introduction to Black Hole Physics, Fig. 8.9
(printed p. 265; local PDF p. 282).
All curves and labels are newly drawn; no source-book image is embedded.
"""

from pathlib import Path
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.path import Path as MplPath
from matplotlib import font_manager
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "fig/chpt02/kn-horizons-ergoregion.pdf"


try:
    # Matplotlib otherwise selects the Black face at index zero of Songti.ttc.
    from fontTools.ttLib import TTCollection
    font_path = font_manager.findfont("Songti SC", fallback_to_default=False)
    collection = TTCollection(font_path)
    regular = next(f for f in collection.fonts
                   if f["name"].getDebugName(1) == "Songti SC"
                   and f["name"].getDebugName(2) == "Regular")
    chinese_font = "GRAVITY Songti Regular"
    for record in regular["name"].names:
        if record.nameID in (1, 4, 6, 16):
            name = chinese_font if record.nameID != 6 else "GRAVITYSongti-Regular"
            record.string = name.encode(record.getEncoding())
    font_cache = tempfile.TemporaryDirectory(prefix="gravity-kn-font-")
    font_path = str(Path(font_cache.name) / "songti-regular.ttf")
    regular.save(font_path)
    font_manager.fontManager.addfont(font_path)
    pdf_fonttype = 42
except (ValueError, StopIteration):
    font_path = subprocess.check_output(["kpsewhich", "FandolSong-Regular.otf"],
                                        text=True).strip()
    font_manager.fontManager.addfont(font_path)
    chinese_font = font_manager.FontProperties(fname=font_path).get_name()
    pdf_fonttype = 3

plt.rcParams.update({
    "font.family": [chinese_font, "STIXGeneral"],
    "font.size": 12.5,
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "pdf.fonttype": pdf_fonttype,
    "ps.fonttype": pdf_fonttype,
    "savefig.facecolor": "white",
})

BLUE = "#275A85"
INNER = "#71818A"
GOLD = "#B77A1C"
PALE_GOLD = "#FBE6B9"
PALE_BLUE = "#EAF0F5"
GREEN = "#26745C"
RED = "#B04B43"
GRAY = "#50545B"


def meridian(r, theta, spin):
    return np.sqrt(np.asarray(r) ** 2 + spin ** 2) * np.sin(theta), r * np.cos(theta)


def annotate(ax, text, point, label, color=GRAY, **kwargs):
    return ax.annotate(
        text, xy=point, xytext=label, color=color, fontsize=12.5,
        ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=color, lw=0.85,
                        shrinkA=3, shrinkB=3),
        **kwargs,
    )


def energy_arrow(ax, vertices, color, lw=1.8):
    path = MplPath(vertices, [MplPath.MOVETO] + [MplPath.CURVE4] * 3)
    arrow = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=15,
                            lw=lw, color=color, zorder=6)
    ax.add_patch(arrow)


def draw():
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.65),
                            gridspec_kw={"width_ratios": [1.0, 1.45]})
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.13, top=0.87, wspace=0.06)

    # All lengths in the left panel are divided by M = 1.
    mass, spin, charge = 1.0, 0.8, 0.3
    gap = np.sqrt(mass ** 2 - spin ** 2 - charge ** 2)
    rp, rm = mass + gap, mass - gap
    th = np.linspace(0.0, np.pi, 800)
    rs = mass + np.sqrt(mass ** 2 - charge ** 2 - spin ** 2 * np.cos(th) ** 2)
    xo, zo = meridian(rp, th, spin)
    xi, zi = meridian(rm, th, spin)
    xs, zs = meridian(rs, th, spin)

    # Check that the static limit joins the horizon at the poles and lies
    # outside it elsewhere. Also check the equatorial static-limit radius.
    assert np.isclose(rs[0], rp) and np.isclose(rs[-1], rp)
    assert np.all(rs >= rp - 1e-13)
    assert np.isclose(mass + np.sqrt(mass ** 2 - charge ** 2), 1.9539392014169457)

    ax = axes[0]
    ax.fill(np.r_[0, xo, 0], np.r_[rp, zo, -rp], color=PALE_BLUE, zorder=0)
    ax.fill(np.r_[xs, xo[::-1]], np.r_[zs, zo[::-1]], color=PALE_GOLD, zorder=1)
    ax.plot(xs, zs, color=GOLD, lw=1.8, zorder=3)
    ax.plot(xo, zo, color=BLUE, lw=1.9, zorder=4)
    ax.plot(xi, zi, color=INNER, lw=1.45, dashes=(4, 3), zorder=3)
    ax.plot([spin], [0], "o", color="#262626", markersize=4.5, zorder=6)
    ax.axhline(0, color="#A5A8AC", lw=0.55, zorder=0)
    ax.axvline(0, color="#A5A8AC", lw=0.7, zorder=0)

    angle = 0.82
    static_r = mass + np.sqrt(mass ** 2 - charge ** 2 - spin ** 2 * np.cos(angle) ** 2)
    annotate(ax, "外静界", meridian(static_r, angle, spin), (2.25, 1.47), GOLD)
    annotate(ax, r"外视界 $r_+$", meridian(rp, 1.22, spin), (2.25, 0.88), BLUE)
    annotate(ax, "能层", (1.98, 0.12), (2.25, 0.28), GOLD)
    annotate(ax, r"内视界 $r_-$", meridian(rm, 2.12, spin), (2.25, -1.10), INNER)
    annotate(ax, "环奇性", (spin, 0), (2.25, -0.56))
    ax.set_xlim(-0.17, 3.23)
    ax.set_ylim(-1.98, 1.98)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(labelsize=10, length=2, color="#888888")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(r"$X/M$", labelpad=3)
    ax.set_ylabel(r"$Z/M$", labelpad=0)
    ax.set_title("（a）KN 的子午截面", fontsize=14, pad=18)
    ax.text(0.5, -0.19, r"$a/M=0.8,\quad Q/M=0.3$", transform=ax.transAxes,
            ha="center", va="top", fontsize=12.5)

    # Equatorial coordinates for Kerr with M = 1 and a = 0.8.
    # The arrows deliberately illustrate energy flow, not integrated geodesics.
    ax = axes[1]
    rp_kerr = 1.0 + np.sqrt(1.0 - spin ** 2)
    horizon = np.sqrt(rp_kerr ** 2 + spin ** 2)
    static = np.sqrt(4.0 + spin ** 2)
    split = (1.96, 0.0)
    assert horizon < np.hypot(*split) < static
    ax.add_patch(Circle((0, 0), static, facecolor=PALE_GOLD, edgecolor=GOLD, lw=1.7))
    ax.add_patch(Circle((0, 0), horizon, facecolor=PALE_BLUE, edgecolor=BLUE, lw=1.9))
    ax.text(-0.50, -0.15, "黑洞", ha="center", va="center", color=BLUE, fontsize=14)
    annotate(ax, "能层", (-1.45, 1.40), (-2.55, 2.15), GOLD)
    annotate(ax, "外视界", (-0.97, -1.50), (-0.60, -1.28), BLUE)
    annotate(ax, "外静界", (-0.65, -2.05), (-1.95, -2.50), GOLD)

    energy_arrow(ax, [(3.13, -1.55), (2.55, -1.35), (1.88, -0.70), split], GRAY)
    energy_arrow(ax, [split, (2.02, 0.65), (2.65, 1.16), (3.14, 1.28)], GREEN)
    energy_arrow(ax, [split, (1.85, 0.50), (1.38, 0.90), (1.04, 1.05)], RED)
    ax.plot(*split, "o", color="#202020", markersize=4, zorder=7)
    ax.text(2.57, -1.78, r"$E_0$ 入射", ha="center", color=GRAY, fontsize=13)
    ax.text(2.60, 1.64, r"$E_+>E_0$", ha="center", color=GREEN, fontsize=13.5)
    ax.text(0.45, 1.18, r"$E_-<0$", ha="center", color=RED, fontsize=13.5)
    ax.text(2.26, -0.17, "分裂点", color=GRAY, ha="left", va="center", fontsize=12)
    ax.set_xlim(-2.7, 3.65)
    ax.set_ylim(-2.72, 2.60)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("（b）Penrose 过程", fontsize=14, pad=18)
    ax.text(0.5, -0.08, r"$E_0=E_++E_-$", transform=ax.transAxes,
            ha="center", va="top", fontsize=14)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.08,
                metadata={"Title": "KN horizons and the Penrose process",
                          "Author": "Original diagram for GRAVITY",
                          "Subject": "Coordinate schematics; not an isometric embedding"})
    plt.close(fig)
    print(OUTPUT)
    print(f"KN: r+={rp:.9f}, r-={rm:.9f}; Kerr split lies in {horizon:.6f}<X<{static:.6f}")


if __name__ == "__main__":
    draw()
