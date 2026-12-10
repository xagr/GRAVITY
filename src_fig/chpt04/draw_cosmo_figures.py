#!/usr/bin/env python3
"""Two original B5-sized scientific figures from chpt04 formulas.

Reproduce from the repository root: python3 src_fig/chpt04/draw_cosmo_figures.py
Dependencies: numpy, scipy, matplotlib; FandolSong (or another CJK serif font).
No source image or book figure is copied. Output PDF/SVG are vector artwork.

References for numerical/formula checks:
  Maggiore, Gravitational Waves vol.2, printed pp.478-479,
  eqs.(19.232),(19.243), and printed p.675, eqs.(22.133)-(22.134).
  chpt04: eq:gw-d-trans and sec:gw-dphase, quartic thermal potential,
  S3(R)=4*pi*sigma*R**2-(4*pi/3)*DeltaV*R**3.
"""
from pathlib import Path
import os
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.special import spherical_jn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'fig/chpt04'
OUT.mkdir(parents=True, exist_ok=True)
font_paths = [
    Path(os.environ.get('COSMO_CJK_FONT', '/Users/ivy/Library/Fonts/FandolSong-Regular.otf')),
    Path('/usr/local/texlive/2025/texmf-dist/fonts/opentype/public/fandol/FandolSong-Regular.otf'),
]
try:
    font_paths += [Path(subprocess.check_output(['kpsewhich','FandolSong-Regular.otf'],text=True).strip())]
except (FileNotFoundError, subprocess.CalledProcessError):
    pass
font_path = next((p for p in font_paths if p.is_file()), None)
if font_path is None:
    raise RuntimeError('Set COSMO_CJK_FONT to a CJK serif font file.')
font_manager.fontManager.addfont(str(font_path))
font_name = font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams.update({
    'font.family': font_name, 'font.size': 8.5,
    'mathtext.fontset': 'stix',
    'axes.titlesize': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'legend.fontsize': 8, 'legend.frameon': False,
    'axes.linewidth': .65, 'lines.linewidth': 1.3,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.unicode_minus': False,
    'pdf.fonttype': 3, 'ps.fonttype': 3, 'svg.fonttype': 'path',
    'savefig.facecolor': 'white',
})
BLUE, ORANGE, INK, GREY = '#24689b', '#b95b21', '#222222', '#777777'
MM = 1 / 25.4

def finish(fig, stem):
    for ext in ('pdf','svg'):
        fig.savefig(OUT/f'{stem}.{ext}', bbox_inches=None)
    fig.savefig(OUT/f'{stem}.png', dpi=220, bbox_inches=None)
    plt.close(fig)

# 1. Separate exact solutions in pure RD/MD; these panels are NOT a joined history.
# x=k*eta, a~eta**p. Hubble crossing k=aH occurs at x=p, not x=1 for both.
x = np.linspace(0, 20, 4001)
rad = np.sinc(x/np.pi)
mat = np.ones_like(x)
mat[1:] = 3*spherical_jn(1,x[1:])/x[1:]
fig, axes = plt.subplots(1,2,figsize=(136*MM,67*MM),sharey=True)
fig.subplots_adjust(left=.105,right=.98,bottom=.20,top=.86,wspace=.20)
for ax, T, p, color, title, formula in [
    (axes[0],rad,1,BLUE,r'(a) 辐射主导  $a\propto\eta$',r'$T_h=\sin x/x$'),
    (axes[1],mat,2,ORANGE,r'(b) 物质主导  $a\propto\eta^2$',r'$T_h=3j_1(x)/x$'),
]:
    ax.axhline(0,color='#b8b8b8',lw=.6,zorder=0)
    ax.axvline(p,color=GREY,ls=(0,(1,2)),lw=.85,label=r'$k=aH$')
    ax.plot(x,T,color=color,lw=1.4,label=formula)
    # Leading short-wave asymptotic envelopes only; never extend to x=0.
    xe=np.linspace(4,20,800)
    env=1/xe if p==1 else 3/xe**2
    ax.plot(xe,env,color=color,ls=(0,(4,2.5)),lw=.8,label='渐近包络')
    ax.plot(xe,-env,color=color,ls=(0,(4,2.5)),lw=.8)
    ax.set(xlim=(0,20),ylim=(-.27,1.08),xticks=[0,5,10,15,20],yticks=[0,.5,1])
    ax.set_xlabel(r'$x=k\eta$',labelpad=3)
    ax.set_title(title,pad=7)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[1],handles[2],handles[0]],[labels[1],labels[2],labels[0]],loc='upper right',handlelength=1.8,labelspacing=.35,borderaxespad=.25)
axes[0].set_ylabel(r'$T_h=h/h_{\mathrm{p}}$',labelpad=4)
finish(fig,'tensor_transfer')

# 2. Potential and bubble free energy use independent dimensionless axes.
# q=E**2/(D*lambda)=1/4, psi=phi/phi_c, theta=T/Tc.
# Tc**2=Tb**2/(1-q), phi_c=2*E*Tc/lambda, V0=lambda*phi_c**4/4.
# Hence V/V0=[(theta**2-1+q)/q]*psi**2-2*theta*psi**3+psi**4.
q=.25
psi=np.linspace(0,1.30,1601)
fig, axes=plt.subplots(1,2,figsize=(136*MM,70*MM))
fig.subplots_adjust(left=.12,right=.985,bottom=.20,top=.86,wspace=.42)
ax=axes[0]
for theta,color,style in [(1.01,BLUE,(0,(4,2))),(1.00,INK,'-'),(.99,ORANGE,(0,(5,1.5,1,1.5)))]:
    V=((theta**2-1+q)/q)*psi**2-2*theta*psi**3+psi**4
    ax.plot(psi,V,color=color,ls=style,lw=1.35,label=rf'$T/T_c={theta:.2f}$')
ax.axhline(0,color='#b8b8b8',lw=.6,zorder=0)
ax.scatter([0,1],[0,0],s=12,color=INK,zorder=3,clip_on=False)
ax.set(xlim=(0,1.30),ylim=(-.09,.30),xticks=[0,.5,1],yticks=[0,.1,.2,.3])
ax.set_xlabel(r'$\psi=\phi/\phi_c$',labelpad=3)
ax.set_ylabel(r'$V/V_0$',labelpad=3)
ax.set_title('(a) 两相的热自由能',pad=7)
ax.legend(loc='upper left',handlelength=1.8,labelspacing=.3,borderaxespad=.3)

# Radius potential: r=R/Rc, Rc=2sigma/DeltaV and S_c=16pi sigma**3/(3DeltaV**2).
# Thus S3/S_c=3r**2-2r**3; r=1 is a maximum (negative mode), not a minimum.
r=np.linspace(0,1.70,1201)
F=3*r**2-2*r**3
ax=axes[1]
ax.axhline(0,color='#b8b8b8',lw=.6,zorder=0)
ax.axvline(1,color=GREY,ls=(0,(1,2)),lw=.75)
ax.plot(r,F,color=INK,lw=1.45)
ax.scatter([1],[1],s=17,color=ORANGE,zorder=3)
ax.text(1.05,1.08,'临界泡',fontsize=8.5,va='bottom')
ax.text(.05,1.34,r'$3r^2-2r^3$',fontsize=10)
for start,end,textpos,label in [(.78,.27,.525,'收缩'),(1.16,1.60,1.38,'长大')]:
    ax.annotate('',xy=(end,-.55),xytext=(start,-.55),arrowprops={'arrowstyle':'->','lw':.8,'color':GREY})
    ax.text(textpos,-.42,label,ha='center',va='bottom',fontsize=8)
ax.set(xlim=(0,1.70),ylim=(-1.2,1.65),xticks=[0,.5,1,1.5],yticks=[-1,0,1])
ax.set_xlabel(r'$r=R/R_c$',labelpad=3)
ax.set_ylabel(r'$S_3(R)/S_3(R_c)$',labelpad=3)
ax.set_title('(b) 表面能与体积能竞争',pad=7)
finish(fig,'phase_transition')

print('Generated tensor_transfer and phase_transition in PDF, SVG, PNG.')
print('Potential parameters: E^2/(D lambda)=0.25; T/Tc=1.01,1,0.99.')
print('Pure-era crossing: RD x=1; MD x=2. Both start with T=1, Tprime=0.')
