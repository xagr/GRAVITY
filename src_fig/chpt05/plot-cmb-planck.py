#!/usr/bin/env python3
"""Rebuild cmb-planck-spectra.pdf from unchanged Planck PR3 public products.

Run from the repository root: python3 src_fig/chpt05/plot-cmb-planck.py
Add --fetch to re-download the official ASCII products and verify their hashes.
The figure plots the supplied D_l and error columns directly, without rebinning,
rescaling, or refitting. The continuous curves are the archived joint best fit.
See fig/chpt05/cmb-planck-sources.txt for provenance, reuse terms, and suggested captions.
"""
from pathlib import Path
import argparse
import hashlib
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "planck-data"
OUT = ROOT / "fig/chpt05"
BASE = "https://irsa.ipac.caltech.edu/data/Planck/release_3/ancillary-data/cosmoparams/"
FILES = {
    "TT": ("COM_PowerSpect_CMB-TT-binned_R3.01.txt", "ed2b8b51b033e668e661f6cf4eb7705f15bcaf358189dfc4a4481cc7020130cd"),
    "TE": ("COM_PowerSpect_CMB-TE-binned_R3.02.txt", "191a588f9000885e931739ddb4f88717c29f79a45abd337837dac8032aed0137"),
    "EE": ("COM_PowerSpect_CMB-EE-binned_R3.02.txt", "bd30fc1121c0d1c2e1a6ac997b30ac14ea1fdd42bc91ecc40d594c00463ffdb2"),
    "model": ("COM_PowerSpect_CMB-base-plikHM-TTTEEE-lowl-lowE-lensing-minimum-theory_R3.01.txt", "50eecd4422e22026070bdacf9fa8a7e7ef3badf4fa50fffea040df669715cf51"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download official files and check hashes")
    parser.add_argument("--preview", type=Path, help="optional PNG preview path")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, (name, digest) in FILES.items():
        path = DATA / name
        if args.fetch:
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise RuntimeError(f"Official product changed: {name}; inspect before plotting")
            path.write_bytes(content)
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise RuntimeError(f"Local data checksum mismatch: {name}")
        arrays[key] = np.loadtxt(path)
    model = arrays["model"]
    # The model columns are L, TT, TE, EE, BB, PP. For TT/TE/EE the
    # archived entries are D_l = l(l+1) C_l / (2 pi), in microkelvin squared.
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9.0, "axes.labelsize": 10.0, "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8, "axes.linewidth": 0.65,
        "xtick.major.width": 0.65, "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.direction": "in", "ytick.direction": "in",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "axes.unicode_minus": True,
    })
    # Exact 12.5 cm width; fonts are sized for final placement, not a scaled poster.
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12.5 / 2.54, 14.2 / 2.54))
    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.085, top=0.948, hspace=0.12)
    obs_color, model_color = "#245a81", "#171717"
    limits = [(0, 6500), (-160, 160), (-22, 53)]
    ticks = [[0, 2000, 4000, 6000], [-100, 0, 100], [-20, 0, 20, 40]]
    for i, (ax, field) in enumerate(zip(axes, ("TT", "TE", "EE"))):
        data = arrays[field]
        ell, dl, lower_error, upper_error = data[:, :4].T
        assert np.all(np.diff(ell) > 0)
        assert np.all(lower_error >= 0) and np.all(upper_error >= 0)
        # Plot all supplied bins and both error bounds, including negative EE
        # estimates and the full errors near the high-multipole end.
        ax.plot(model[:, 0], model[:, i + 1], color=model_color, lw=1.0, zorder=2)
        ax.errorbar(ell, dl, yerr=np.vstack((lower_error, upper_error)),
                    fmt="o", markersize=2.35, markeredgewidth=0,
                    color=obs_color, ecolor=obs_color, elinewidth=0.65,
                    capsize=0, zorder=3)
        ax.set_ylim(*limits[i])
        ax.set_yticks(ticks[i])
        ax.set_ylabel(r"$T_0^2\mathcal{D}^{" + field + r"}_{\ell}\;[\mu\mathrm{K}^{2}]$", labelpad=6)
        ax.text(0.025, 0.98, f"({chr(97+i)})  {field}", transform=ax.transAxes,
                ha="left", va="top", fontsize=9.2, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.grid(axis="y", color="#dedede", lw=0.45, zorder=0)
        if field in ("TE", "EE"):
            ax.axhline(0, color="#777777", linewidth=0.6, zorder=1)
    axes[-1].set_xlim(0, 2550)
    axes[-1].set_xticks([0, 500, 1000, 1500, 2000, 2500])
    axes[-1].set_xlabel(r"$\ell$", labelpad=3)
    legend = [Line2D([], [], color=obs_color, marker="o", ls="none", ms=3),
              Line2D([], [], color=model_color, lw=1)]
    axes[0].legend(legend, ["Binned data", r"Best-fit $\Lambda$CDM"],
                   frameon=False, loc="upper right", fontsize=8.8,
                   handlelength=2.0, handletextpad=0.55, borderaxespad=0.8)
    fig.suptitle("Planck 2018 (PR3)", fontsize=10.3, y=0.986)
    out = OUT / "cmb-planck-spectra.pdf"
    fig.savefig(out, metadata={
        "Title": "Planck 2018 TT, TE and EE angular power spectra",
        "Author": "Original plot from Planck Collaboration public data",
        "Subject": "Planck PR3 binned power spectra and archived base-LCDM best fit; data via NASA/IPAC IRSA",
        "Keywords": "CMB, Planck 2018, PR3, TT, TE, EE, angular power spectrum",
    })
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.preview, dpi=180)
    plt.close(fig)
    print(out)
    print("Verified source data: TT 83 bins; TE 66 bins; EE 66 bins.")


if __name__ == "__main__":
    main()
