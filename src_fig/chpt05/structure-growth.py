"""Rebuild the original dust+Lambda growth illustration in Chapter 5.

Run: python3 src_fig/chpt05/structure-growth.py [--preview-dir PATH]
Requires numpy, scipy, matplotlib, and fonttools with a CJK font (prefers Songti SC Regular).

The flat background contains pressureless matter and a cosmological constant,
with Omega_m0=0.315 and Omega_Lambda0=0.685 (the chapter's illustrative
baseline). Radiation and neutrino free streaming are omitted. No observations
are plotted. All curves have the early matter-era normalization D_+/a -> 1.

D_+(a) = a hyp2f1(1/3,1;11/6; -b a^3), b=Omega_Lambda0/Omega_m0,
f = d ln D_+/d ln a, with the derivative evaluated analytically. The script
independently checks D_+ against the growth integral and an ODE integration.
The dashed approximation f=Omega_m(a)^(6/11) is explicitly identified.

Sources: chpt05, eq:cosmo-growth-integral; Baumann, Cosmology, Sec. 5.2.2,
printed pp. 177-178, eq. (5.65); Weinberg, Cosmology, Sec. 8.1, printed
pp. 406-408, eqs. (8.1.15)-(8.1.21) and Table 8.1. Original computed plot.
"""
from pathlib import Path
import argparse
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import hyp2f1

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "fig/chpt05"
OUT.mkdir(parents=True, exist_ok=True)
OM, OL = .315, .685
B = OL/OM


def style():
    cache = tempfile.TemporaryDirectory(prefix="gravity-structure-growth-font-")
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
        "axes.linewidth": .65, "lines.linewidth": 1.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    return cache


def growth(a):
    a = np.asarray(a)
    h = hyp2f1(1/3, 1, 11/6, -B*a**3)
    derivative = h-(6/11)*B*a**3*hyp2f1(4/3, 2, 17/6, -B*a**3)
    return a*h, derivative/h


def verify():
    e = lambda a: np.sqrt(OM*a**-3+OL)
    for a in [.01, .1, .5, 1., 5., 10.]:
        integ = 2.5*OM*e(a)*quad(lambda x: x**1.5/(OM+OL*x**3)**1.5,
                              0, a, epsabs=1e-12, epsrel=1e-11)[0]
        assert np.isclose(growth(a)[0], integ, rtol=2e-9)
    # D_NN + (2 - 3 Omega_m/2) D_N - 3 Omega_m D/2 = 0.
    def rhs(n, y):
        om = 1/(1+B*np.exp(3*n))
        return [y[1], -(2-1.5*om)*y[1]+1.5*om*y[0]]
    ai = 1e-4
    sol = solve_ivp(rhs, (np.log(ai), np.log(10)), [ai, ai],
                    rtol=2e-10, atol=1e-13, dense_output=True)
    assert sol.success
    a = np.geomspace(.01, 10, 100)
    d, f = growth(a)
    ode = sol.sol(np.log(a))
    assert np.max(np.abs(ode[0]/d-1)) < 2e-8
    assert np.max(np.abs(ode[1]/ode[0]-f)) < 2e-8
    # Cross-check Weinberg Table 8.1, where C(x)=D/a and x=b a^3.
    for x, c in [(0.1, .9826), (1.0, .8725), (2.0, .7981), (3.5, .7254)]:
        assert abs(hyp2f1(1/3, 1, 11/6, -x)-c) < 5.1e-5


def make(preview_dir=None):
    verify()
    font_cache = style()
    blue, orange = "#245a81", "#b95e28"
    a = np.geomspace(.01, 10, 1000)
    d, f = growth(a)
    d0, f0 = growth(1.)
    fig, (upper, lower) = plt.subplots(2, 1, figsize=(12.5/2.54, 10.8/2.54),
                                      sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.14, right=.975, bottom=.12, top=.97, hspace=.14)
    for ax in [upper, lower]:
        ax.set_xscale("log")
        ax.axvspan(1, 10, color=".95", lw=0)
        ax.axvline(1, color=".6", lw=.7, ls=":")
        ax.set_xlim(.01, 10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=".9", lw=.5)
    upper.loglog(a, a, color=".45", ls=(0, (5, 3)), label="纯尘埃：$D_+=a$")
    upper.loglog(a, d, color=blue, lw=1.8, label=r"尘埃 $+\,\Lambda$")
    upper.set_ylim(.009, 13)
    upper.set_yticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"])
    upper.set_ylabel(r"增长因子 $D_+(a)$")
    upper.legend(loc="upper left", frameon=False, fontsize=8.7, handlelength=2.4)
    upper.text(.035, .35, r"物质期 $D_+/a\to1$", transform=upper.transAxes, fontsize=8.7)
    upper.text(2.2, 6.5, "未来", fontsize=8.5, color=".4")
    upper.plot(1, d0, "o", color=blue, ms=3.5)
    upper.annotate(r"$D_+(1)=%.3f$" % d0, xy=(1, d0), xytext=(.19, .13),
                   textcoords="data", fontsize=9, color=blue,
                   arrowprops={"arrowstyle": "-", "lw": .65, "color": blue})
    lower.axhline(1, color=".45", ls=(0, (5, 3)), lw=1.2)
    lower.plot(a, f, color=blue, lw=1.8, label="精确增长解")
    lower.plot(a, (1+B*a**3)**(-6/11), color=orange, ls=(0, (2, 2)), lw=1.35,
               label=r"近似 $f=\Omega_{\rm m}^{6/11}$")
    lower.plot(1, f0, "o", color=blue, ms=3.5)
    lower.annotate(r"$f(1)=%.3f$" % f0, xy=(1, f0), xytext=(.11, .30),
                   fontsize=9, color=blue,
                   arrowprops={"arrowstyle": "-", "lw": .65, "color": blue})
    lower.text(.015, .77, r"$\Omega_{\rm m0}=0.315$", fontsize=8.7)
    lower.text(.015, .61, r"$\Omega_{\Lambda0}=0.685$", fontsize=8.7)
    lower.set_ylim(-.025, 1.085)
    lower.set_yticks([0, .5, 1], ["0", "0.5", "1"])
    lower.set_ylabel(r"增长率 $f=\mathrm{d}\ln D_+/\mathrm{d}\ln a$")
    lower.set_xlabel(r"尺度因子 $a$（今天 $a=1$）")
    lower.set_xticks([.01, .1, 1, 10], ["0.01", "0.1", "1", "10"])
    lower.legend(loc="upper right", frameon=False, fontsize=8.2,
                 bbox_to_anchor=(1.0, .94), handlelength=2.4)
    fig.savefig(OUT / "structure-growth.pdf")
    if preview_dir:
        preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview_dir / "structure-growth.png", dpi=200)
    plt.close(fig)
    font_cache.cleanup()
    print(f"Verified growth: D_+(1)={d0:.9f}, f(1)={f0:.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path)
    make(parser.parse_args().preview_dir)
