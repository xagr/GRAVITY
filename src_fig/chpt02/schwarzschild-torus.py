#!/usr/bin/env python3
"""Original constant-angular-momentum torus figure for chpt02.tex.

Selection reference: Straumann, General Relativity, Figs. 8.7-8.8 (PDF p.502).
Computed from this chapter's Schwarzschild formula, not traced from the book.
Coordinates are x=r sin(theta), z=r cos(theta), not proper distances.
Run with python3; requires numpy, scipy, matplotlib and fontTools.
"""
from pathlib import Path
import json, subprocess, tempfile
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Wedge

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'fig/chpt02'
try:
    from fontTools.ttLib import TTCollection
    coll=TTCollection(font_manager.findfont('Songti SC',fallback_to_default=False))
    face=next(f for f in coll.fonts if f['name'].getDebugName(1)=='Songti SC' and f['name'].getDebugName(2)=='Regular')
    name='GRAVITY Torus Songti'
    for rec in face['name'].names:
        if rec.nameID in (1,4,6,16):
            rec.string=(name if rec.nameID!=6 else 'GRAVITYTorusSongti').encode(rec.getEncoding())
    cache=tempfile.TemporaryDirectory(prefix='gravity-torus-font-')
    fp=Path(cache.name)/'songti.ttf';face.save(fp)
    font_manager.fontManager.addfont(str(fp));pdftype=42
except (ValueError,StopIteration):
    fp=subprocess.check_output(['kpsewhich','FandolSong-Regular.otf'],text=True).strip()
    font_manager.fontManager.addfont(fp)
    name=font_manager.FontProperties(fname=fp).get_name();pdftype=3
plt.rcParams.update({'font.family':[name,'STIXGeneral'],'mathtext.fontset':'stix',
 'font.size':11,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,
 'pdf.fonttype':pdftype,'axes.unicode_minus':False,'axes.linewidth':.7})

ell=3.8
lcirc=lambda r:r**1.5/(r-2)
cusp=brentq(lambda r:lcirc(r)-ell,4,6)
centre=brentq(lambda r:lcirc(r)-ell,6,20)
Weq=lambda r:-.5*np.log(1/(1-2/r)-ell**2/r**2)
Wc=Weq(cusp);Wmin=Weq(centre)
outer=brentq(lambda r:Weq(r)-Wc,centre+.01,100)
x=np.linspace(.01,17.2,1700);z=np.linspace(-4.6,4.6,920)
X,Z=np.meshgrid(x,z);R=np.hypot(X,Z)
with np.errstate(divide='ignore',invalid='ignore'):
    inv_e2=1/(1-2/R)-ell**2/X**2
    W=-.5*np.log(inv_e2)
W=np.ma.masked_where((R<=2)|(inv_e2<=0)|(X<cusp)|~np.isfinite(W),W)
fig,ax=plt.subplots(figsize=(6.6,3.55),layout='constrained')
ax.contourf(X,Z,W,levels=[Wmin-1e-6,Wc],colors=['#e4edf4'])
ax.contour(X,Z,W,levels=np.linspace(Wmin+.001,Wc-.001,4),colors=['#296487'],linewidths=1.)
ax.contour(X,Z,W,levels=[Wc],colors=['#b45e22'],linewidths=1.8)
ax.add_patch(Wedge((0,0),2,-90,90,color='#303030',zorder=5))
ax.axhline(0,color='.70',lw=.6,ls='--',zorder=0)
ax.scatter([cusp],[0],s=26,color='#b45e22',zorder=10)
ax.scatter([centre],[0],s=22,color='#296487',zorder=10)
kw=dict(arrowstyle='-',lw=.8,color='.25')
ax.annotate('尖点',xy=(cusp,0),xytext=(4.6,2.2),ha='center',arrowprops=kw)
ax.text(centre,.40,'压强最大处',ha='center',fontsize=10)
edge_z=brentq(lambda zz: -.5*np.log(1/(1-2/np.hypot(14.,zz))-ell**2/14.**2)-Wc,0,6)
ax.annotate('临界等势面',xy=(14.,edge_z),xytext=(12.7,4.8),ha='center',color='#a14f1c',arrowprops=kw)
ax.annotate('外视界',xy=(1.45,1.38),xytext=(1.0,3.4),ha='center',arrowprops=kw)
ax.annotate('',xy=(2.12,0),xytext=(cusp-.12,0),arrowprops=dict(arrowstyle='-|>',color='#b45e22',lw=1.6))
ax.text(3.15,-.8,'溢流方向',ha='center',fontsize=10,color='#a14f1c')
ax.set(xlim=(0,17.2),ylim=(-4.6,5.25),xlabel=r'$r\sin\theta/M$',ylabel=r'$r\cos\theta/M$')
ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)
ax.set_xticks([0,2,4,6,8,10,12,14,16]);ax.set_yticks([-4,-2,0,2,4])
OUT.mkdir(exist_ok=True)
fig.savefig(OUT/'schwarzschild-torus.pdf',bbox_inches='tight',pad_inches=.04)
checks={'ell_over_M':ell,'cusp_r_over_M':cusp,'centre_r_over_M':centre,'outer_edge_r_over_M':outer,'W_cusp':Wc,'W_centre':Wmin,'circle_condition_residual':max(abs(lcirc(cusp)-ell),abs(lcirc(centre)-ell))}
assert 4<cusp<6<centre<outer and Wmin<Wc<0
print(json.dumps(checks,indent=2))
