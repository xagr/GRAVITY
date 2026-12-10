#!/usr/bin/env python3
"""Two original, equation-driven figures for GRAVITY/chpt/chpt04.tex.

Run from the repository root:
  python3 src_fig/chpt04/draw_theory_figures.py [--output-dir PATH] [--font PATH]
Dependencies: NumPy, Matplotlib. No external data or source-book images.
All distances in the source model are normalized by semimajor axis a;
all times by orbital angular frequency Omega. PDF/SVG retain vectors.
"""
from pathlib import Path
import argparse
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('--output-dir',type=Path,default=ROOT / 'fig/chpt04')
parser.add_argument('--font',type=Path,default=Path(subprocess.check_output(['kpsewhich', 'FandolSong-Regular.otf'], text=True).strip()))
args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)
if args.font.exists():
    fm.fontManager.addfont(str(args.font))
    family=fm.FontProperties(fname=str(args.font)).get_name()
else:
    family='Noto Sans CJK SC'
plt.rcParams.update({
    'font.family':[family, 'DejaVu Serif'],'font.size':9.3,'axes.labelsize':9.3,
    'axes.titlesize':9.5,'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.fontsize':9,'mathtext.fontset':'stix',
    'axes.unicode_minus':False,'axes.linewidth':0.55,
    'xtick.major.width':0.55,'ytick.major.width':0.55,
    'xtick.major.size':3,'ytick.major.size':3,
    'pdf.fonttype':3,'ps.fonttype':42,'svg.fonttype':'path',
    'savefig.facecolor':'white','figure.facecolor':'white',
})
BLUE='#17658C'; ORANGE='#B7532E'; GRAY='#6B7075'
CM=1/2.54

def save(fig,name):
    # Fixed physical size, rather than tight cropping, keeps the LaTeX scale exact.
    for ext in ['pdf','svg','png']:
        fig.savefig(args.output_dir/f'{name}.{ext}',dpi=240)
    plt.close(fig)

def eccentric_polarizations(ell,e):
    """Face-on leading-quadrupole h+/h0 and hx/h0, with h0=4Gmu a^2 Omega^2/(c^4D).

    u-e sin(u)=ell. X=(x^2-y^2)/a^2, Y=2xy/a^2.
    For any F(u), F_{,ell ell}=(D F_{,uu}-e sin(u) F_{,u})/D^3,
    with D=1-e cos(u). No numerical time differentiation is used.
    """
    u=ell+e*np.sin(ell)
    for _ in range(35):
        step=(u-e*np.sin(u)-ell)/(1-e*np.cos(u)); u-=step
        if np.max(np.abs(step))<2e-14: break
    if np.max(np.abs(u-e*np.sin(u)-ell))>1e-12:
        raise RuntimeError('Kepler solver did not converge')
    d=1-e*np.cos(u); du=e*np.sin(u)
    xu=-2*(1-e*e/2)*np.sin(2*u)+2*e*np.sin(u)
    xuu=-4*(1-e*e/2)*np.cos(2*u)+2*e*np.cos(u)
    yu=np.sqrt(1-e*e)*(2*np.cos(2*u)-2*e*np.cos(u))
    yuu=np.sqrt(1-e*e)*(-4*np.sin(2*u)+2*e*np.sin(u))
    return (d*xuu-du*xu)/(4*d**3),(d*yuu-du*yu)/(4*d**3)

ell=np.linspace(-np.pi,np.pi,5001)
hp,hc=eccentric_polarizations(ell,0.)
assert np.max(np.abs(hp+np.cos(2*ell)))<2e-14
assert np.max(np.abs(hc+np.sin(2*ell)))<2e-14
for e in [0.,.4,.7]:
    hp0,hc0=eccentric_polarizations(np.array([0.]),e)
    assert np.isclose(hp0[0],-(2+e)/(2*(1-e)),rtol=2e-14)
    assert abs(hc0[0])<1e-14

fig,axes=plt.subplots(3,1,figsize=(12.5*CM,10.5*CM),sharex=True,sharey=True)
fig.subplots_adjust(left=.15,right=.975,bottom=.135,top=.88,hspace=.13)
for ax,e in zip(axes,[0.,.4,.7]):
    hp,hc=eccentric_polarizations(ell,e)
    ax.axvline(0,color='#B0B5B9',lw=.65,ls=(0,(2,3)),zorder=0)
    ax.axhline(0,color='#D7DADD',lw=.5,zorder=0)
    ax.plot(ell/(2*np.pi),hp,color=BLUE,lw=1.35,label=r'$h_+$')
    ax.plot(ell/(2*np.pi),hc,color=ORANGE,lw=1.2,ls=(0,(4,2.2)),label=r'$h_\times$')
    ax.text(.02,.81,rf'$e={e:.1f}$',transform=ax.transAxes,
            bbox={'facecolor':'white','edgecolor':'none','pad':1.2})
    ax.set_xlim(-.5,.5);ax.set_ylim(-4.9,4.9);ax.set_yticks([-4,0,4])
    ax.spines[['top','right']].set_visible(False)
axes[0].legend(loc='lower left',bbox_to_anchor=(.40,1.08),ncol=2,frameon=False,
               handlelength=2.3,columnspacing=1.4,borderaxespad=0)
fig.text(.15,.955,'沿轨道法线观察',ha='left',va='top',fontsize=9.5)
fig.text(.027,.51,r'归一化应变 $h/h_0$',ha='center',va='center',rotation=90)
axes[-1].set_xticks([-.5,-.25,0,.25,.5])
axes[-1].set_xlabel(r'轨道时间 $(t-t_{\rm p})/P_{\rm b}$')
axes[-1].text(.50,.83,'近心点',transform=axes[-1].transAxes,ha='center',va='center',
             fontsize=9,bbox={'facecolor':'white','edgecolor':'none','pad':1.0})
save(fig,'eccentric_time_polarizations')

# Exact resonant cavity average and normal-incidence single-round-trip response.
# x=omega L/c; a=r1*r2. H_arm=e^{-ix}sinc(x); H_cav=(1-a)/(1-a e^{-2ix}).
# Add dense points around the free-spectral-range resonances to resolve both
# cavity peaks and the coincident arm zeros without interpolation artefacts.
x=np.geomspace(1e-3,7.0,6500)
for center in [np.pi,2*np.pi]:
    off=np.geomspace(1e-7,.35,700)
    x=np.concatenate([x,center-off,[center],center+off])
x=np.sort(x[(x>=1e-3)&(x<=7)])
arm=np.abs(np.sinc(x/np.pi))
fig,axes=plt.subplots(2,1,figsize=(12.5*CM,11.2*CM),sharex=True)
fig.subplots_adjust(left=.16,right=.97,bottom=.12,top=.94,hspace=.34)
for a,col in [(.90,BLUE),(.99,ORANGE)]:
    cavity=(1-a)/np.sqrt((1-a)**2+4*a*np.sin(x)**2)
    xp=(1-a)/(2*a)
    low=1/np.sqrt(1+(x/xp)**2)
    axes[0].plot(x,cavity,color=col,lw=1.3,label=rf'$a={a:.2f}$')
    # Only show the approximation in/near its nominal long-wave range.
    sel=x<=.7
    axes[0].plot(x[sel],low[sel],color=col,lw=.85,ls=(0,(3,2)),alpha=.85)
    axes[1].plot(x,arm*cavity,color=col,lw=1.3)
axes[1].plot(x,arm,color=GRAY,lw=1.0,ls=(0,(2,2)),zorder=1,
             label=r'仅单次往返 $|\sin x/x|$')
for ax in axes:
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(1e-3,7)
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(FuncFormatter(lambda value, position: rf'$10^{{{int(round(np.log10(value)))}}}$'))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(which='major',color='#D5D8DA',lw=.35,alpha=.65)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(which='minor',length=1.8,width=.4)
    for pos in [np.pi,2*np.pi]:
        ax.axvline(pos,color='#B8BDC1',lw=.55,ls=(0,(1,3)),zorder=0)
axes[0].set_ylim(3e-3,1.5);axes[1].set_ylim(1e-5,1.5)
axes[0].set_title('(a) 储光平均',loc='left',pad=5)
axes[1].set_title('(b) 同时计入单次光路平均',loc='left',pad=5)
axes[0].set_ylabel(r'$|H_{\rm cav}|$')
axes[1].set_ylabel(r'$|H_{\rm arm}H_{\rm cav}|$')
axes[1].set_xlabel(r'无量纲频率 $x=\omega L/c$')
axes[0].legend(loc='lower left',frameon=False,ncol=2,handlelength=2.0,
               borderaxespad=.4,columnspacing=1.0)
axes[0].text(.04,.38,'实线：精确式\n虚线：单极点近似',transform=axes[0].transAxes,
             fontsize=9,va='top',linespacing=1.5,
             bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':1.0})
axes[1].legend(loc='lower left',frameon=False,handlelength=2.0,borderaxespad=.4)
for pos,lab in [(np.pi,r'$\pi$'),(2*np.pi,r'$2\pi$')]:
    axes[0].text(pos,1.53,lab,ha='center',va='bottom',fontsize=9)
save(fig,'cavity_and_flight_response')
print('Generated two vector PDFs, SVGs, and PNG previews in',args.output_dir)
