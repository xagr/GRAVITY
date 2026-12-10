"""Rebuild the original comoving-scale illustration in Chapter 5.

Run: python3 src_fig/chpt05/inflation-hubble.py [--preview-dir PATH]
Requires numpy, matplotlib, and fonttools with a CJK font (prefers Songti SC Regular).

This is a schematic background, not a fit to observations. N=ln(a/a_e),
L_e=(a_e H_e)^(-1), and L_H/L_e is exp(-N) for -6<=N<=0,
exp(N) for 0<=N<=3, and exp(3+(N-3)/2) thereafter. These are the
constant-H inflation, radiation, and dust laws. The abrupt joins idealize
instantaneous reheating and matter-radiation equality. Stage durations are
deliberately schematic. The particle horizon obeys d chi_p/dN=L_H, with
the EXAMPLE initial condition chi_p(-6)=L_H(-6). It is not universal.

Teaching context: Baumann, Cosmology, Fig. 4.7 (printed p. 144), and
the distinction in Sec. 4.2.1; the plot and its numerical choices are original.
"""
from pathlib import Path
import argparse
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fig/chpt05"
OUT.mkdir(parents=True, exist_ok=True)


def style():
    cache = tempfile.TemporaryDirectory(prefix="gravity-inflation-hubble-font-")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ["Songti SC", "Noto Serif CJK SC", "STSong", "SimSun"]
                   if n in fonts), None)
    if family is None:
        raise RuntimeError("Install Songti SC or Noto Serif CJK SC for Chinese labels.")
    if family == "Songti SC":
        # TTC face zero is Black: extract Regular and give it an unambiguous name.
        from fontTools.ttLib import TTCollection
        source = next(f.fname for f in font_manager.fontManager.ttflist if f.name == family)
        collection = TTCollection(source)
        regular = next(f for f in collection.fonts
                       if f["name"].getDebugName(1) == "Songti SC"
                       and f["name"].getDebugName(2) == "Regular")
        family = "GRAVITY Songti Regular"
        for record in regular["name"].names:
            if record.nameID in (1, 4, 6, 16):
                value = "GRAVITYSongti-Regular" if record.nameID == 6 else family
                record.string = value.encode(record.getEncoding())
        target = Path(cache.name)/"gravity-songti-regular.ttf"
        regular.save(target)
        font_manager.fontManager.addfont(str(target))
    plt.rcParams.update({
        "font.family": [family, "STIXGeneral"], "font.size": 9,
        "mathtext.fontset": "stix", "axes.unicode_minus": False,
        "axes.linewidth": .65, "lines.linewidth": 1.4,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    return cache


def scales(n):
    n = np.asarray(n)
    lh = np.exp(np.where(n <= 0, -n, np.where(n <= 3, n, 3+(n-3)/2)))
    # Exact integral of L_H dN, including a nonzero particle horizon at N_i.
    chi = np.where(n <= 0, 2*np.exp(6)-np.exp(-n),
                   np.where(n <= 3, 2*np.exp(6)+np.exp(n)-2,
                            2*np.exp(6)+np.exp(3)-2
                            +2*np.exp(3)*(np.exp((n-3)/2)-1)))
    return lh, chi


def make(preview_dir=None):
    font_cache = style()
    blue, orange, green = "#245a81", "#b95e28", "#317368"
    fig, ax = plt.subplots(figsize=(12.5/2.54, 8.8/2.54))
    fig.subplots_adjust(left=.145, right=.975, bottom=.24, top=.90)
    n = np.linspace(-6, 8, 1501)
    lh, chi = scales(n)
    assert np.all(np.diff(chi) > 0)
    for x, level in [(-4, 4), (5, 4), (-2, 2), (2, 2)]:
        assert np.isclose(scales(x)[0], np.exp(level))
    ax.axvspan(-6, 0, color=blue, alpha=.045, lw=0)
    for x in [0, 3]:
        ax.axvline(x, color=".75", lw=.7, ls=":", zorder=0)
    ax.semilogy(n, lh, color=blue, lw=1.8, zorder=3)
    ax.semilogy(n, chi, color=".35", ls=(0, (4, 2)), lw=1.2)
    ax.text(4.0, np.exp(7.20), r"粒子视界 $\chi_{\rm p}$", color=".3", fontsize=9)
    for level, color, name, crosses in [
            (4, orange, r"$1/q_1$", (-4, 5)),
            (2, green, r"$1/q_2$", (-2, 2))]:
        ax.axhline(np.exp(level), color=color, ls=(0, (5, 3)), lw=1.0)
        ax.text(7.65, np.exp(level+.17), name, color=color, ha="right", fontsize=10)
        ax.plot(crosses, [np.exp(level)]*2, "o", ms=4,
                mec=color, mfc="white", mew=1.05, zorder=5)
    ax.text(-3.5, np.exp(4.55), "离开", color=orange, ha="center", fontsize=8.5)
    ax.text(5.0, np.exp(4.48), "再入", color=orange, ha="center", fontsize=8.5)
    ax.text(.35, np.exp(3.54), r"$q_1<aH$", color=orange, ha="center", fontsize=10)
    ax.text(.35, np.exp(3.08), "Hubble 半径外", color=orange, ha="center", fontsize=8.5)
    ax.text(-2.7, np.exp(5.65), r"$L_H=(aH)^{-1}$", color=blue, ha="center", fontsize=10)
    ax.text(-4.5, np.exp(1.05), r"$L_H\propto a^{-1}$", color=blue, fontsize=10)
    ax.text(.25, np.exp(.35), r"$L_H\propto a$", color=blue, fontsize=10)
    ax.text(4.8, np.exp(1.10), r"$L_H\propto a^{1/2}$", color=blue, fontsize=10)
    ax.text(-3, 1.045, "暴涨", transform=ax.get_xaxis_transform(), ha="center")
    ax.text(1.5, 1.045, "辐射主导", transform=ax.get_xaxis_transform(), ha="center")
    ax.text(5.5, 1.045, "物质主导", transform=ax.get_xaxis_transform(), ha="center")
    ax.set_xlim(-6, 8)
    ax.set_ylim(np.exp(-.2), np.exp(7.6))
    ax.set_xticks([-6, 0, 3, 8], [r"$a_i$", r"$a_e$"+"\n暴涨结束", r"$a_{\rm eq}$"+"\n等密度", ""])
    ax.set_yticks(np.exp([0, 2, 4, 6]), ["1", r"$e^2$", r"$e^4$", r"$e^6$"])
    ax.minorticks_off()
    ax.set_xlabel("尺度因子 $a$（对数刻度；阶段长短为示意）", labelpad=10)
    ax.set_ylabel(r"共动长度 $/\,L_e$（对数刻度）")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "inflation-hubble.pdf")
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / "inflation-hubble.png", dpi=200)
    plt.close(fig)
    font_cache.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path)
    make(parser.parse_args().preview_dir)
