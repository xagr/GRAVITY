#!/usr/bin/env python3
"""Rebuild the chapter 5 thermal-history figures; all curves are calculations.

Run from the repository root:
  python3 src_fig/chpt05/thermal-figures.py --preview-dir /tmp/thermal-preview

Dependencies: numpy, scipy, matplotlib, fonttools; a CJK font (Songti SC, Noto Serif CJK
SC, or STSong). PDFs are vector output, designed for a 12.5 cm text width.

Equations/parameters: chpt05.tex, eq:cosmo-y-freeze, eq:cosmo-peebles,
eq:cosmo-matter-temperature, eq:cosmo-background-opacity; the two numerical
example tables tab:cosmo-freeze-example and tab:cosmo-recomb-example.
This uses the same equations and constants as the earlier thermal-check.py.
The freeze-out calculation assumes radiation domination, constant g*=g*s=85,
a self-conjugate m=100 GeV particle with g=2, and sigma*v=2e-9 GeV^-2.
Recombination is the chapter's effective three-level hydrogen atom with neutral
helium from z=1800, no late reionization, and its explicit alpha_B fit. It is
not a precision recombination code. The visibility integrates from z=30;
the neglected z<30 residual-electron optical depth is about 1e-4. It is per
unit REDSHIFT, not per conformal time, so its maximum is near 1079, not 1090.
There are no observed points, and no curves are traced from a source image.

Related figures (conceptual comparison, not copied):
  Baumann, Cosmology, Figs. 3.10, 3.17, 3.18 (printed pp.101,121,123;
    supplied PDF pp.123,143,145).
  Weinberg, Cosmology, Figs. 3.2 and 2.2 (printed pp.189,125;
    supplied PDF pp.208,144).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid, quad, trapezoid
from scipy.special import kn
from scipy.constants import c, hbar, k, G, m_e, m_p, sigma
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import NullFormatter, ScalarFormatter, FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'fig/chpt05'

BLUE = '#245a81'
GRAY = '#777777'
PALE = '#d5dfe4'


def set_style(font_cache):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ['Songti SC', 'Noto Serif CJK SC', 'STSong', 'SimSun', 'STHeiti']
    cjk = next((name for name in candidates if name in fonts), None)
    if cjk is None:
        raise RuntimeError('Install Songti SC or Noto Serif CJK SC for Chinese labels.')
    # macOS's Songti collection starts with the Black face. FreeType's default
    # TTC face would silently make labels bold; extract the named Regular face.
    if cjk == 'Songti SC':
        from fontTools.ttLib import TTCollection
        source = next(f.fname for f in font_manager.fontManager.ttflist if f.name == cjk)
        collection = TTCollection(source)
        selected = next(f for f in collection.fonts
            if f['name'].getDebugName(1) == 'Songti SC'
            and f['name'].getDebugName(2) == 'Regular')
        family = 'GRAVITY Songti Regular'
        for record in selected['name'].names:
            if record.nameID in (1,4,6,16):
                name = family if record.nameID != 6 else 'GRAVITYSongti-Regular'
                record.string = name.encode(record.getEncoding())
        target = font_cache/'gravity-songti-regular.ttf'
        selected.save(target)
        font_manager.fontManager.addfont(str(target))
        cjk = family
    plt.rcParams.update({
        'font.family': [cjk, 'STIXGeneral'], 'font.size': 9.0,
        'mathtext.fontset': 'stix', 'axes.unicode_minus': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.labelsize': 9.7, 'xtick.labelsize': 8.7, 'ytick.labelsize': 8.7,
        'legend.fontsize': 9.0, 'axes.linewidth': .6,
        'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.minor.width': .4, 'ytick.minor.width': .4,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'lines.linewidth': 1.45, 'savefig.facecolor': 'white',
    })


def frame(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', which='major', color='#e6e6e6', lw=.45)
    ax.set_axisbelow(True)


def freezeout():
    mpl, mass, g, gstar, sv = 1.22089e19, 100., 2., 85., 2.e-9
    lam = .264*np.sqrt(gstar)*mpl*mass*sv
    def equilibrium(x):
        return 45*g/(4*np.pi**4*gstar)*np.asarray(x)**2*kn(2, x)
    def rhs(x, u):
        return [-lam/x**2*(np.exp(u[0])-equilibrium(x)**2*np.exp(-u[0]))]
    sol = solve_ivp(rhs, (5., 2000.), [np.log(equilibrium(5.))],
                    method='Radau', rtol=2e-9, atol=1e-10, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    yinf = 1/(1/np.exp(sol.sol(2000.)[0])+lam/2000.)
    table_x = np.array([10., 20., 23., 25., 30., 50., 100.])
    table_y = np.array([5.85e-6, 7.18e-10, 7.36e-11, 3.21e-11,
                        1.42e-11, 6.68e-12, 4.78e-12])
    relative = np.max(np.abs(np.exp(sol.sol(table_x)[0])/table_y-1))
    assert relative < .004, 'Freeze-out curve disagrees with the chapter table.'
    x = np.geomspace(5., 1000., 1000)
    return x, np.exp(sol.sol(x)[0]), equilibrium(x), yinf, float(relative)


def recombination():
    H0 = 67.4e3/3.0856775814913673e22
    om, T0, Yp = .315, 2.7255, .245
    ob = .02237/.674**2
    ar, eV = 4*sigma/c, 1.602176634e-19
    orad = ar*T0**4/c**2*(1+.2271073177*3.044)/(3*H0**2/(8*np.pi*G))
    nh0 = (1-Yp)*ob*(3*H0**2/(8*np.pi*G))/m_p
    fhe = Yp/(4*(1-Yp))
    sigT, lya, lam2 = 6.6524587321e-29, 121.567e-9, 8.22
    def hubble(z):
        return H0*np.sqrt(om*(1+z)**3+orad*(1+z)**4+1-om-orad)
    def alpha(T):
        # The chapter's cm^3/s coefficient converted to m^3/s.
        return 1.4377e-16*T**(-.6166)/(1+5.085e-3*T**.5300)
    def saha(z):
        T = T0*(1+np.asarray(z))
        logS = (1.5*np.log(m_e*k*T/(2*np.pi*hbar*hbar))
                -13.6*eV/(k*T)-np.log(nh0*(1+np.asarray(z))**3))
        # Stable positive root; no overflow at low temperature.
        rootS = np.exp(.5*logS)
        return 2*rootS/(np.sqrt(rootS**2+4)+rootS)
    def rhs(z, y):
        xe, Tm = y
        Tg, nh, H = T0*(1+z), nh0*(1+z)**3, hubble(z)
        beta = (alpha(Tg)*(m_e*k*Tg/(2*np.pi*hbar*hbar))**1.5
                * np.exp(-3.4*eV/(k*Tg)))
        K = lya**3/(8*np.pi*H)
        C = (1+K*lam2*nh*(1-xe))/(1+K*(lam2+beta)*nh*(1-xe))
        dxe = C/(H*(1+z))*(nh*alpha(Tm)*xe**2
                -beta*(1-xe)*np.exp(-10.2*eV/(k*Tg)))
        gammaC = 8*sigT*ar*Tg**4/(3*m_e*c)*xe/(1+fhe+xe)
        dTm = (2*H*Tm-gammaC*(Tg-Tm))/(H*(1+z))
        return [dxe, dTm]
    sol = solve_ivp(rhs, (1800., 30.), [saha(1800.), T0*1801],
                    method='Radau', rtol=1e-9, atol=[1e-12, 1e-7],
                    dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    z = np.linspace(30., 1800., 20000)
    xe, Tm = sol.sol(z)
    dtaudz = nh0*(1+z)**2*xe*sigT*c/hubble(z)
    tau = cumulative_trapezoid(dtaudz, z, initial=0)
    p = dtaudz*np.exp(-tau)
    imax = np.argmax(p)
    table_z = np.array([1600.,1400.,1200.,1100.,1000.,800.,500.,200.,100.,50.])
    table_xe = np.array([.994,.808,.326,.145,.0484,.00351,6.76e-4,3.33e-4,2.69e-4,2.36e-4])
    relative = np.max(np.abs(sol.sol(table_z)[0]/table_xe-1))
    assert relative < .004, 'Recombination curve disagrees with the chapter table.'
    assert abs(trapezoid(p, z)-1) < 1e-5, 'Visibility normalization error.'
    tau_low_est = quad(lambda zz: nh0*(1+zz)**2*xe[0]*sigT*c/hubble(zz),0,30)[0]
    return z, xe, saha(z), p, {
        'z_peak': float(z[imax]), 'tau_at_peak': float(tau[imax]),
        'z_tau_one': float(np.interp(1,tau,z)), 'nH0_m3': float(nh0),
        'Omega_r': float(orad), 'table_max_relative_error': float(relative),
        'neglected_z_below_30_tau_estimate': float(tau_low_est),
        'visibility_integral': float(trapezoid(p,z)),
    }


def save(fig, name, output, preview):
    fig.savefig(output/(name+'.pdf'), metadata={
        'Title': name, 'Author': 'GRAVITY chapter 5',
        'Subject': 'Numerical illustration of the explicit textbook example; no observational data',
        'Keywords': 'cosmology, thermal history, numerical calculation',
        'CreationDate': None, 'ModDate': None,
    })
    if preview:
        fig.savefig(preview/(name+'.png'), dpi=220)
    plt.close(fig)


def plot_freeze(output, preview):
    x, y, yeq, yinf, err = freezeout()
    fig, ax = plt.subplots(figsize=(12.5/2.54, 7.6/2.54))
    fig.subplots_adjust(left=.13, right=.975, bottom=.19, top=.96)
    ax.loglog(x, y, color=BLUE, label=r'实际丰度 $Y$')
    ax.loglog(x, np.maximum(yeq, 1e-300), color=GRAY, ls='--', lw=1.2,
              label=r'平衡丰度 $Y_{\rm eq}$')
    ax.axhline(yinf, color=BLUE, ls=':', lw=.8)
    ax.set(xlim=(5,1000), ylim=(1e-13,1e-3),
           xlabel=r'温度倒数 $x=m_\chi/T$', ylabel=r'每熵粒子数 $Y=n_\chi/s$')
    ax.set_xticks([5,10,20,50,100,500,1000])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([1e-3,1e-5,1e-7,1e-9,1e-11,1e-13])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: r'$10^{%d}$' % round(np.log10(v))))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc='upper right', frameon=False, handlelength=2.4)
    ax.annotate(r'$x_{\rm f}\simeq23$', xy=(23,np.interp(23,x,y)),
                xytext=(44,1e-8), color='#333333',
                arrowprops={'arrowstyle':'-', 'lw':.65, 'color':'#666666'})
    ax.annotate('冻结后继续湮灭', xy=(55,np.interp(55,x,y)), xytext=(115,1.2e-10),
                color=BLUE, arrowprops={'arrowstyle':'-', 'lw':.65, 'color':BLUE})
    ax.text(95,6.5e-13,r'$Y_\infty\simeq3.72\times10^{-12}$',color=BLUE)
    frame(ax)
    save(fig,'thermal-freezeout',output,preview)
    return {'Y_infinity':float(yinf),'Omega_h2':float(2.74e10*yinf),
            'table_max_relative_error':err}


def plot_recomb(output, preview):
    z, xe, xeq, p, metrics = recombination()
    fig, (top, bottom) = plt.subplots(2,1,sharex=True,
        figsize=(12.5/2.54,10.3/2.54),gridspec_kw={'height_ratios':[1.2,1]})
    fig.subplots_adjust(left=.145, right=.975, bottom=.12, top=.96, hspace=.16)
    top.semilogy(z,xe,color=BLUE,label='三能级计算')
    top.semilogy(z,np.maximum(xeq,1e-300),color=GRAY,ls='--',lw=1.2,label='Saha 平衡')
    top.set(ylim=(1e-4,1.8),ylabel=r'自由电子份额 $x_e$')
    top.set_yticks([1,1e-1,1e-2,1e-3,1e-4])
    top.yaxis.set_major_formatter(FuncFormatter(lambda v,pos: r'$10^{%d}$' % round(np.log10(v))))
    top.yaxis.set_minor_formatter(NullFormatter())
    top.legend(loc='upper right',frameon=False,handlelength=2.4)
    top.text(.025,.78,'(a)',transform=top.transAxes)
    top.annotate('残余自由电子',xy=(90,np.interp(90,z,xe)),
        xytext=(530,1.8e-3), color=BLUE,
        arrowprops={'arrowstyle':'-','lw':.65,'color':BLUE})
    bottom.plot(z,p*1e3,color=BLUE)
    bottom.fill_between(z,0,p*1e3,color=BLUE,alpha=.09,lw=0)
    bottom.set(xlim=(1800,0),ylim=(0,4.8),xlabel=r'红移 $z$（向右为降温）',
               ylabel=r'$10^3\,p_{\rm last}(z)$')
    bottom.set_xticks([1800,1500,1200,900,600,300,0])
    bottom.text(.025,.88,'(b)',transform=bottom.transAxes)
    zp=metrics['z_peak']
    for ax in (top,bottom):
        ax.axvline(zp,color=PALE,lw=.7,ls=':',zorder=0)
        frame(ax)
    bottom.annotate(r'$z_*\simeq1079$',xy=(zp,np.max(p)*1e3),
        xytext=(760,3.45),color=BLUE,
        arrowprops={'arrowstyle':'-','lw':.65,'color':BLUE})
    save(fig,'thermal-recombination',output,preview)
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    parser.add_argument('--preview-dir',type=Path)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.preview_dir: args.preview_dir.mkdir(parents=True,exist_ok=True)
    font_cache = args.preview_dir or Path(tempfile.mkdtemp(prefix='gravity-thermal-font-'))
    set_style(font_cache)
    metrics={'freezeout':plot_freeze(args.output_dir,args.preview_dir),
             'recombination':plot_recomb(args.output_dir,args.preview_dir)}
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
    if args.preview_dir:
        (args.preview_dir/'validation.json').write_text(json.dumps(metrics,indent=2)+'\n')

if __name__=='__main__':
    main()
