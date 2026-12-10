"""Reproduce two compact-star figures from the equations in chpt02.tex.

Figure choices follow Straumann, General Relativity (2nd ed.), Figs. 7.2
and 7.4, PDF pages 394 and 411. All plotted curves are newly integrated;
no curve is traced or copied from those figures. Units in the ODEs are
dimensionless; the reported values below use SI constants.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.constants import G, c, hbar, physical_constants
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar


ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "fig" / "chpt02"
FIG.mkdir(parents=True, exist_ok=True)
M_SUN = 1.98847e30
M_E = physical_constants["electron mass"][0]
M_N = physical_constants["neutron mass"][0]
# Use the measured neutron mass as the common reference nucleon mass for
# the idealized WD model; this leaves the roughly one-percent differences
# associated with nuclear binding/reference-mass conventions explicit.
M_B = M_N
MU_E = 2.0
BLUE, ORANGE, GREY = "#25608e", "#c97726", "#707070"

# Use a bundled macOS CJK font when available. No LaTeX installation is
# needed to rerun the numerical calculations or to make these PDF figures.
for candidate in (
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
):
    if Path(candidate).exists():
        font_manager.fontManager.addfont(candidate)
        CJK = font_manager.FontProperties(fname=candidate).get_name()
        break
else:
    CJK = "sans-serif"

plt.rcParams.update({
    "font.family": [CJK, "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "axes.linewidth": 0.7,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "savefig.facecolor": "white",
})


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", width=0.7, length=3)
    ax.grid(alpha=0.14, linewidth=0.6)
    ax.set_axisbelow(True)


# White dwarfs: the exact zero-temperature electron EOS with Newtonian
# gravity. z_c=sqrt(1+x_c^2), phi=z/z_c, xi=kappa*z_c*r. Introduce
# v=-xi^2 phi' to integrate the second-order Thomas--Fermi equation.
RHO_WD = MU_E * M_B * M_E**3 * c**3 / (3 * np.pi**2 * hbar**3)
KAPPA_WD = np.sqrt(4 * np.pi * G * MU_E * M_B * RHO_WD / (M_E * c**2))
WD_MASS_UNIT = 4 * np.pi * RHO_WD / KAPPA_WD**3
XI_LE = 6.89684861937696
OMEGA_LE = 2.01823595096623
M_CH = WD_MASS_UNIT * OMEGA_LE


def white_dwarf(xc, rtol=2e-10):
    zc = np.hypot(1.0, xc)
    surface = 1.0 / zc
    source_c = (xc / zc)**3
    eps = 1e-5

    def ode(xi, state):
        phi, v = state
        source = max((phi - surface) * (phi + surface), 0.0)**1.5
        return [-v / xi**2, xi**2 * source]

    def stop(xi, state):
        return state[0] - surface
    stop.terminal, stop.direction = True, -1
    initial = [1 - source_c * eps**2 / 6, source_c * eps**3 / 3]
    result = solve_ivp(ode, (eps, 400), initial, events=stop,
                       method="DOP853", rtol=rtol, atol=2e-12,
                       max_step=0.5)
    if not result.t_events[0].size:
        raise RuntimeError(f"White-dwarf surface not reached: xc={xc}")
    xi = result.t_events[0][0]
    v = result.y_events[0][0, 1]
    return np.array([WD_MASS_UNIT * v / M_SUN,
                     xi / (KAPPA_WD * zc) / 1000])


# Neutron stars: rho_bar and p_bar are total energy density and pressure
# divided by rho_star*c^2. The central x_c is the neutron Fermi momentum
# divided by m_n*c. h=log(mu/(m_n*c^2))=log(1+x^2)/2 is the enthalpy
# variable; dh=dp/(rho*c^2+p). Its zero is the stellar surface.
RHO_NS = M_N**4 * c**3 / (3 * np.pi**2 * hbar**3)
R_NS = c / np.sqrt(4 * np.pi * G * RHO_NS)
M_NS = c**2 * R_NS / G


def neutron_eos(x):
    if x < 0.08:
        # Stable series avoid cancellation of O(x) terms near the surface.
        x2 = x*x
        rho = x**3 * (1 + 3*x2/10 - 3*x2**2/56 + x2**3/48
                       - 15*x2**4/1408 + 21*x2**5/3328)
        pressure = x**5 * (1/5 - x2/14 + x2**2/24 - 5*x2**3/176
                           + 35*x2**4/1664 - 63*x2**5/3840)
    else:
        z = np.hypot(1.0, x)
        rho = 3/8 * (x*(2*x*x+1)*z - np.arcsinh(x))
        pressure = 1/8 * (x*(2*x*x-3)*z + 3*np.arcsinh(x))
    return rho, pressure


def neutron_star(xc, rtol=2e-10):
    hc = np.log1p(xc*xc)/2
    rho_c, p_c = neutron_eos(xc)
    eps = 1e-6

    def ode(radius, state):
        h, mass = state
        x = np.sqrt(max(np.expm1(2*max(h, 0)), 0))
        rho, pressure = neutron_eos(x)
        dh = -(mass + radius**3 * pressure) / (radius*(radius-2*mass))
        return [dh, radius**2 * rho]

    def stop(radius, state):
        return state[0]
    stop.terminal, stop.direction = True, -1
    initial = [hc - (rho_c/3+p_c)*eps**2/2, rho_c*eps**3/3]
    result = solve_ivp(ode, (eps, 500), initial, events=stop,
                       method="DOP853", rtol=rtol, atol=2e-12,
                       max_step=0.2)
    if not result.t_events[0].size:
        raise RuntimeError(f"Neutron-star surface not reached: xc={xc}")
    radius = result.t_events[0][0]
    mass = result.y_events[0][0, 1]
    return np.array([M_NS*mass/M_SUN, R_NS*radius/1000,
                     RHO_NS*rho_c/1000])  # Msun, km, g/cm^3


def main():
    xc_wd = np.geomspace(0.025, 400, 190)
    wd = np.array([white_dwarf(x) for x in xc_wd])
    # The nonrelativistic Lane--Emden branch uses the same physical constants.
    k_nr = (3*np.pi**2)**(2/3)*hbar**2 / (5*M_E*(MU_E*M_B)**(5/3))
    mass_nr = np.linspace(0.025, 1.65, 250)*M_SUN
    r_nr = (13.101 * k_nr**3 / G**3 / mass_nr)**(1/3)/1000

    fig, ax = plt.subplots(figsize=(5.51, 3.48), constrained_layout=True)
    style(ax)
    ax.plot(wd[:, 0], wd[:, 1]/1000, color=BLUE, lw=1.9,
            label="完整零温电子物态")
    ax.plot(mass_nr/M_SUN, r_nr/1000, color=GREY, ls="--", lw=1.2,
            label="非相对论近似")
    ax.axvline(M_CH/M_SUN, color=ORANGE, ls=(0, (4, 3)), lw=1.2)
    ax.text(M_CH/M_SUN-0.035, 15.4,
            r"$M_{\rm Ch}$", ha="right", va="top",
            color=ORANGE, fontsize=10)
    ax.text(0.08, 0.08, r"$\mu_e=2$，Newton 引力", transform=ax.transAxes,
            fontsize=9)
    ax.set(xlabel=r"质量 $M/M_\odot$", ylabel=r"半径 $R/(10^3\,\mathrm{km})$",
           xlim=(0, 1.65), ylim=(0, 16))
    ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.35, 0.98))
    fig.savefig(FIG / "white-dwarf-mass-radius.pdf")
    plt.close(fig)

    coarse = np.geomspace(0.08, 4.0, 120)
    coarse_ns = np.array([neutron_star(x) for x in coarse])
    first = int(np.argmax(coarse_ns[:, 0]))
    result = minimize_scalar(lambda logx: -neutron_star(np.exp(logx))[0],
                             bounds=np.log(coarse[first-1:first+2:2]),
                             method="bounded", options={"xatol": 2e-9})
    xc_peak = np.exp(result.x)
    peak = neutron_star(xc_peak)
    stable_x = np.geomspace(0.08, xc_peak, 120)
    unstable_x = np.geomspace(xc_peak, 4.0, 100)
    stable = np.array([neutron_star(x) for x in stable_x])
    unstable = np.array([neutron_star(x) for x in unstable_x])
    fig, axes = plt.subplots(1, 2, figsize=(5.51, 3.12),
                             constrained_layout=True)
    for ax in axes:
        style(ax)
        ax.set_ylabel(r"质量 $M/M_\odot$")
        ax.set_ylim(0, 0.85)
    axes[0].semilogx(stable[:, 2], stable[:, 0], color=BLUE, lw=1.8,
                    label="径向稳定支")
    axes[0].semilogx(unstable[:, 2], unstable[:, 0], color=ORANGE,
                    lw=1.6, ls="--", label="失稳后分支")
    axes[0].plot(peak[2], peak[0], "o", color="black", ms=3.5)
    axes[0].annotate(r"$M_{\max}\simeq0.71M_\odot$", xy=(peak[2], peak[0]),
                     xytext=(1e14, 0.79), fontsize=9,
                     arrowprops={"arrowstyle": "-", "lw": 0.6, "color": GREY})
    axes[0].set_xlabel(r"中心密度 $\rho_c/c^2\ (\mathrm{g\,cm^{-3}})$")
    axes[0].set_xlim(2e12, 1.5e18)
    axes[0].set_xticks([1e13, 1e15, 1e17])
    axes[0].legend(loc="lower right", frameon=False)
    axes[1].plot(stable[:, 1], stable[:, 0], color=BLUE, lw=1.8)
    axes[1].plot(unstable[:, 1], unstable[:, 0], color=ORANGE, lw=1.6, ls="--")
    axes[1].plot(peak[1], peak[0], "o", color="black", ms=3.5)
    axes[1].set(xlabel=r"半径 $R\ (\mathrm{km})$", xlim=(4, 35))
    axes[1].text(0.94, 0.90, "自由中子气体\nTOV 平衡序列", ha="right", va="top",
                 transform=axes[1].transAxes, fontsize=9)
    fig.savefig(FIG / "neutron-star-sequence.pdf")
    plt.close(fig)

    # Two independent accuracy checks: tighten the ODE tolerance at the
    # neutron-star peak and compare the WD high-density end to Lane--Emden.
    tight_peak = neutron_star(xc_peak, rtol=2e-12)
    values = {
        "source_figures": {
            "white_dwarf": "Straumann, Fig. 7.2, printed p.382 / PDF p.394",
            "neutron_star": "Straumann, Fig. 7.4, printed p.399 / PDF p.411",
        },
        "constants_SI": {"G": G, "c": c, "hbar": hbar,
                          "m_e": M_E, "m_n": M_N, "m_N_reference": M_B,
                          "M_sun": M_SUN},
        "white_dwarf": {
            "mu_e": MU_E,
            "reference_baryon_mass": "measured neutron mass used as common nucleon reference",
            "rho_star_kg_m3": RHO_WD,
            "kappa_inverse_km": 1/KAPPA_WD/1000,
            "M_Ch_Msun": M_CH/M_SUN,
            "high_xc": float(xc_wd[-1]),
            "high_xc_mass_Msun": float(wd[-1, 0]),
            "relative_to_M_Ch": float(wd[-1, 0]*M_SUN/M_CH),
            "monotonically_increasing_mass": bool(np.all(np.diff(wd[:, 0])>0)),
            "monotonically_decreasing_radius": bool(np.all(np.diff(wd[:, 1])<0)),
        },
        "neutron_star": {
            "rho_star_kg_m3": RHO_NS,
            "first_peak_xc": float(xc_peak),
            "first_peak_mass_Msun": float(peak[0]),
            "first_peak_radius_km": float(peak[1]),
            "first_peak_total_energy_equivalent_density_g_cm3": float(peak[2]),
            "first_peak_rest_mass_density_g_cm3": float(RHO_NS*xc_peak**3/1000),
            "first_peak_compactness_2GM_Rc2": float(2*G*peak[0]*M_SUN/(peak[1]*1000*c**2)),
            "tight_tolerance_relative_change": ((tight_peak-peak)/peak).tolist(),
            "physics": "ideal zero-temperature free neutrons; spherical nonrotating stars; not a bound on realistic neutron-star masses",
        },
    }
    print(json.dumps(values, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
