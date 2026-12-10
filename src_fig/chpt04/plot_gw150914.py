#!/usr/bin/env python3
"""Reproduce two GW150914 strain panels at a B5 text width of 12.5 cm.

Source: https://gwosc.org/events/GW150914/ (Fig. 1, top row).
Data: gw150914-observed-H.txt and gw150914-observed-L.txt, preserved verbatim.
Columns: seconds after 2015-09-14 09:50:45 UTC, strain * 1e21.
The source data already include 35--350 Hz band-pass and spectral-line
band-reject filtering. This script adds no filtering, resampling, alignment,
normalization, or sign reversal. In particular, the detectors retain their
own measured time series on the same absolute-time coordinate.
Data license: CC BY 4.0, https://gwosc.org/acknowledgement/.
Citation: R. Abbott et al., SoftwareX 13 (2021) 100658,
https://doi.org/10.1016/j.softx.2021.100658.
Run from the repository root: python3 src_fig/chpt04/plot_gw150914.py
(requires numpy and matplotlib).
"""
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FormatStrFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fig/chpt04"
OUT.mkdir(parents=True, exist_ok=True)
font_path = subprocess.check_output(
    ["kpsewhich", "FandolSong-Regular.otf"], text=True,
).strip()
if not font_path:
    raise RuntimeError("TeX Live's FandolSong-Regular.otf is required.")
font_manager.fontManager.addfont(font_path)
chinese_font = font_manager.FontProperties(fname=font_path).get_name()

plt.rcParams.update({
    "font.family": [chinese_font, "STIXGeneral"],
    "font.size": 9.5,
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 3,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})

fig, axes = plt.subplots(2, 1, figsize=(12.5 / 2.54, 8.8 / 2.54), sharex=True)
fig.subplots_adjust(left=0.14, right=0.98, bottom=0.16, top=0.98, hspace=0.14)
for ax, suffix, name, color in zip(
    axes, ("H", "L"), ("Hanford (H1)", "Livingston (L1)"),
    ("#a23a2e", "#24608c"),
):
    data = np.loadtxt(HERE / f"gw150914-observed-{suffix}.txt")
    assert data.shape == (3441, 2)
    assert np.all(np.diff(data[:, 0]) > 0)
    ax.plot(data[:, 0], data[:, 1], color=color, lw=0.85)
    ax.axhline(0, color="0.75", lw=0.5, zorder=0)
    ax.set_xlim(0.25, 0.46)
    ax.set_ylim(-1.35, 1.35)
    ax.set_yticks([-1, 0, 1])
    ax.set_ylabel(r"应变 $h$（$10^{-21}$）", labelpad=5)
    ax.text(0.025, 0.92, name, transform=ax.transAxes, va="top", fontsize=9.5)
    ax.tick_params(top=True, right=True, width=0.6, length=3)

axes[1].set_xticks([0.25, 0.30, 0.35, 0.40, 0.45])
axes[1].xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
axes[1].set_xlabel("时间（s）", labelpad=4)
fig.savefig(OUT / "gw150914-observed.pdf")
fig.savefig(OUT / "gw150914-observed.png", dpi=300)
plt.close(fig)
print("Wrote gw150914-observed.pdf and .png (12.5 × 8.8 cm).")
