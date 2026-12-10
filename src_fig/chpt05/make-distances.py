#!/usr/bin/env python3
"""Rebuild distances.pdf from the background example in chpt05.tex.

Run from the repository root: python3 src_fig/chpt05/make-distances.py
Requires numpy, scipy and matplotlib; no observational data are fitted here.
Reference for the choice of plot: Baumann (2022), Fig. 2.8, p. 34.
The three distances use this chapter's flat radiation + matter + Lambda model.
"""
from pathlib import Path
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fig/chpt05"
OUT.mkdir(parents=True, exist_ok=True)
try:
    font_path = font_manager.findfont("Songti SC", fallback_to_default=False)
    from fontTools.ttLib import TTCollection
    collection = TTCollection(font_path)
    regular = next(f for f in collection.fonts
                   if f['name'].getDebugName(1) == 'Songti SC'
                   and f['name'].getDebugName(2) == 'Regular')
    chinese_font = 'GRAVITY Songti Regular'
    for record in regular['name'].names:
        if record.nameID in (1, 4, 6, 16):
            name = chinese_font if record.nameID != 6 else 'GRAVITYSongti-Regular'
            record.string = name.encode(record.getEncoding())
    font_cache = tempfile.TemporaryDirectory(prefix='gravity-distance-font-')
    font_path = str(Path(font_cache.name) / 'songti-regular.ttf')
    regular.save(font_path)
    font_manager.fontManager.addfont(font_path)
    pdf_fonttype = 42
except ValueError:
    font_path = subprocess.check_output(
        ["kpsewhich", "FandolSong-Regular.otf"], text=True
    ).strip()
    font_manager.fontManager.addfont(font_path)
    chinese_font = font_manager.FontProperties(fname=font_path).get_name()
    # CFF outlines need Type 3 output with matplotlib's PDF backend.
    pdf_fonttype = 3

plt.rcParams.update({
    "font.family": [chinese_font, "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 10,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "lines.linewidth": 1.6,
    "pdf.fonttype": pdf_fonttype, "axes.unicode_minus": False,
})
H0 = 67.4  # km / s / Mpc
c = 299792.458  # km / s
Om = 0.315
Or = 9.2e-5
OL = 1 - Om - Or


def E(z):
    return np.sqrt(Or * (1 + z)**4 + Om * (1 + z)**3 + OL)


def DC(z):
    """Line-of-sight comoving distance, in Gpc."""
    return c / H0 / 1000 * quad(lambda x: 1 / E(x), 0, z,
                               epsabs=1e-11, epsrel=1e-11)[0]


z = np.linspace(0, 6, 601)
dc = np.array([DC(x) for x in z])
da = dc / (1 + z)
dl = dc * (1 + z)
zpeak = brentq(lambda x: c / H0 / 1000 * (1+x) / E(x) - DC(x), 1, 3)
dapeak = DC(zpeak) / (1 + zpeak)

# Two panels keep the turnover of d_A readable without breaking an axis.
fig, (ax, detail) = plt.subplots(1, 2, figsize=(5.10, 2.65),
                               gridspec_kw={"width_ratios": [1.22, 1]})
fig.subplots_adjust(left=.11, right=.98, bottom=.21, top=.97, wspace=.40)
ax.plot(z, dl, color="#b95e28", label=r"$d_L$")
ax.plot(z, dc, color="#245a81", ls="--", label=r"$D_{\rm C}$")
ax.plot(z, da, color="#333333", ls="-.", label=r"$d_A$")
ax.set(xlim=(0, 6), ylim=(0, 65), xlabel=r"红移 $z$", ylabel="距离 / Gpc")
ax.set_xticks([0, 2, 4, 6])
ax.set_yticks([0, 20, 40, 60])
ax.legend(frameon=False, loc="upper left", handlelength=1.8, labelspacing=.15)
detail.plot(z, da, color="#333333")
detail.plot(zpeak, dapeak, "o", color="#b95e28", ms=3.5)
detail.annotate(r"$z\simeq %.2f$" % zpeak, xy=(zpeak, dapeak),
                xytext=(2.35, 1.02), fontsize=9,
                arrowprops={"arrowstyle": "-", "color": "#777777", "lw": .7})
detail.set(xlim=(0, 6), ylim=(0, 2), xlabel=r"红移 $z$", ylabel=r"$d_A$ / Gpc")
detail.set_xticks([0, 2, 4, 6])
detail.set_yticks([0, .5, 1, 1.5, 2])
for a in (ax, detail):
    a.tick_params(direction="in", length=3)
    a.grid(axis="y", color=".90", lw=.5, zorder=0)
fig.savefig(OUT / "distances.pdf", metadata={
    "Title": "Cosmological distances in the chapter 5 background example",
    "Creator": "make-distances.py", "CreationDate": None, "ModDate": None,
})
print(f"Angular-diameter maximum: z={zpeak:.8f}, d_A={dapeak:.8f} Gpc")
for zi in (1, 3):
    d = DC(zi)
    print(f"z={zi}: D_C={d:.8f}, d_A={d/(1+zi):.8f}, d_L={d*(1+zi):.8f} Gpc")
