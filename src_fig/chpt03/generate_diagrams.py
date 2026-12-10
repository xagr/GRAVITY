"""Original geometric illustrations for chapter 3; run with Python + matplotlib.

Run from the repository root: python3 src_fig/chpt03/generate_diagrams.py
Outputs vector PDFs in fig/chpt03. Preview PNGs are written only when
CHPT03_PREVIEW_DIR is set. No observational data or source images are modified.
"""
from pathlib import Path
import os
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'fig' / 'chpt03'
OUT.mkdir(parents=True, exist_ok=True)
FONT = subprocess.check_output(
    ['/Library/TeX/texbin/kpsewhich', 'FandolSong-Regular.otf'], text=True
).strip()
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({
    'font.family': 'FandolSong', 'font.size': 10,
    'mathtext.fontset': 'stix', 'axes.unicode_minus': False,
    'pdf.fonttype': 42, 'savefig.facecolor': 'white',
})
BLUE, GRAY, LIGHT = '#245778', '#737373', '#c5c5c5'


def finish(fig, name):
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.04)
    if directory := os.environ.get('CHPT03_PREVIEW_DIR'):
        Path(directory).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(directory) / f'{name}.png', dpi=180,
                    bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def arrow(ax, start, end, color='black', lw=0.9, size=8, **kwargs):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
                 mutation_scale=size, linewidth=lw, color=color, **kwargs))


def arc(ax, points, color=BLUE):
    ax.plot(points[:, 0], points[:, 1], color=color, lw=1)
    arrow(ax, points[-5], points[-1], color=color, size=7)


def orbital_elements():
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.45))
    omega_node, inc = np.deg2rad([35, 42])
    node = np.array([np.cos(omega_node), np.sin(omega_node), 0])
    tangent = np.array([-np.sin(omega_node) * np.cos(inc),
                        np.cos(omega_node) * np.cos(inc), np.sin(inc)])
    normal = np.cross(node, tangent)
    proj = np.array([[1, -.55, 0], [0, .3, .85]])
    project = lambda v: np.asarray(v) @ proj.T
    t = np.linspace(0, 2 * np.pi, 400)
    ax = axes[0]
    reference = project(1.15 * np.c_[np.cos(t), np.sin(t), np.zeros_like(t)])
    plane = project(1.15 * (np.cos(t)[:, None] * node
                          + np.sin(t)[:, None] * tangent))
    ax.fill(reference[:, 0], reference[:, 1], color='#f1f1f1', zorder=0)
    ax.plot(*reference.T, color=GRAY, ls='--', lw=.8)
    ax.plot(*plane.T, color=BLUE, lw=1.3)
    for vec, label, offset in [([1.5, 0, 0], '$X$', (.05, -.06)),
                               ([0, 0, 1.62], '$Z$', (-.07, .06)),
                               (1.6 * normal, r'$\boldsymbol{h}$', (.04, .04))]:
        end = project(vec)
        arrow(ax, (0, 0), end)
        ax.text(*(end + offset), label, fontsize=12)
    end = project(1.8 * node)
    arrow(ax, project(-1.4 * node), end, color=BLUE)
    ax.text(*(end + [.05, -.05]), '升交点\n方向', color=BLUE, fontsize=9)
    a = np.linspace(0, omega_node, 80)
    arc(ax, project(.83 * np.c_[np.cos(a), np.sin(a), np.zeros_like(a)]))
    ax.text(.55, -.13, r'$\Omega_{\rm node}$', color=BLUE, fontsize=12)
    a = np.linspace(0, inc, 80)
    normal_arc = .85 * np.c_[np.sin(a) * np.sin(omega_node),
                            -np.sin(a) * np.cos(omega_node), np.cos(a)]
    arc(ax, project(normal_arc))
    ax.text(.25, .8, '$i$', color=BLUE, fontsize=12)
    ax.scatter([0], [0], color='black', s=12, zorder=4)
    ax.text(-.22, -.18, '$O$', fontsize=11)
    ax.text(-1.43, -.45, '参考平面', color=GRAY, fontsize=9)
    ax.text(-1.29, .69, '轨道面', color=BLUE, fontsize=9)
    ax.text(.05, 1.55, '（a）轨道面的取向', ha='center', fontsize=11)
    ax.set(xlim=(-1.55, 1.6), ylim=(-1.17, 1.72), aspect='equal')

    ax = axes[1]
    omega, anomaly, eccentricity = np.deg2rad(32), np.deg2rad(72), .44
    radius = (1 - eccentricity ** 2) / (1 + eccentricity * np.cos(t))
    xy = np.c_[radius * np.cos(t + omega), radius * np.sin(t + omega)]
    ax.plot(*xy.T, color=BLUE, lw=1.3)
    peri = (1 - eccentricity) * np.array([np.cos(omega), np.sin(omega)])
    particle_r = (1 - eccentricity ** 2) / (1 + eccentricity * np.cos(anomaly))
    particle = particle_r * np.array([np.cos(omega + anomaly), np.sin(omega + anomaly)])
    arrow(ax, (0, 0), (1.22, 0), color=GRAY)
    ax.text(1.24, -.04, '升交点方向', ha='right', va='top', color=GRAY, fontsize=9)
    ax.plot([0, peri[0]], [0, peri[1]], color=GRAY, lw=.85)
    arrow(ax, (0, 0), particle, color=BLUE)
    for r, start, end in [(.36, 0, omega), (.23, omega, omega + anomaly)]:
        a = np.linspace(start, end, 80)
        arc(ax, np.c_[r * np.cos(a), r * np.sin(a)])
    ax.text(.39, .04, r'$\omega$', color=BLUE, fontsize=12)
    ax.text(.09, .28, '$f$', color=BLUE, fontsize=12)
    ax.scatter([0, peri[0], particle[0]], [0, peri[1], particle[1]],
               s=[17, 15, 23], c=['black', BLUE, BLUE], zorder=4)
    ax.text(-.04, -.15, '焦点', ha='center', fontsize=9)
    ax.text(*(peri + [.04, .04]), '近心点', fontsize=9)
    ax.text(*(particle + [-.08, .06]), '天体', ha='right', fontsize=9)
    ax.text(*(particle / 2 + [-.12, -.01]), '$r$', fontsize=12, color=BLUE)
    ax.text(.05, 1.55, r'（b）从 $+\boldsymbol{h}$ 一侧看', ha='center', fontsize=11)
    ax.set(xlim=(-1.55, 1.6), ylim=(-1.17, 1.72), aspect='equal')
    for ax in axes:
        ax.axis('off')
    fig.subplots_adjust(wspace=.17, left=.01, right=.99, top=.98, bottom=.01)
    finish(fig, 'orbital-elements')


def polarizations():
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 5.25))
    # Each 2-D matrix is the restriction of the chapter's H_ij to the named plane.
    modes = [
        ('加偏振', r'h_+', 'x', 'y', np.diag([1., -1.]), False),
        ('叉偏振', r'h_\times', 'x', 'y', np.array([[0., 1.], [1., 0.]]), False),
        ('呼吸模式', r'h_{\rm b}', 'x', 'y', np.eye(2), False),
        ('矢量模式', r'h_{\rm x}', 'z', 'x', np.array([[0., 1.], [1., 0.]]), True),
        ('矢量模式', r'h_{\rm y}', 'z', 'y', np.array([[0., 1.], [1., 0.]]), True),
        ('纵向模式', r'h_{\rm l}', 'z', 'x', np.diag([1., 0.]), True),
    ]
    t = np.linspace(0, 2 * np.pi, 401)
    circle = np.c_[np.cos(t), np.sin(t)]
    dots_t = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    dots = np.c_[np.cos(dots_t), np.sin(dots_t)]
    for ax, (name, symbol, horizontal, vertical, mode, longitudinal_plane) in zip(axes.flat, modes):
        ax.plot(*circle.T, color=LIGHT, lw=.9)
        # Deliberately enlarged displacement: delta xi = H xi_0 / 2.
        for phase, style in [(1, '-'), (-1, '--')]:
            transform = np.eye(2) + phase * .27 * mode
            warped, particles = circle @ transform.T, dots @ transform.T
            ax.plot(*warped.T, color=BLUE, ls=style, lw=1.05)
            if phase == 1:
                ax.scatter(*particles.T, s=8, color=BLUE, zorder=3)
        arrow(ax, (-1.42, 0), (1.45, 0), color=LIGHT, lw=.6, size=6)
        arrow(ax, (0, -1.42), (0, 1.45), color=LIGHT, lw=.6, size=6)
        ax.text(1.47, -.08, f'${horizontal}$', fontsize=10)
        ax.text(.06, 1.41, f'${vertical}$', fontsize=10)
        ax.set_title(f'{name}  ${symbol}$', fontsize=11, pad=7)
        if longitudinal_plane:
            arrow(ax, (-.65, -1.7), (.45, -1.7), color='black', size=7)
            ax.text(.53, -1.7, '$+z$', va='center', fontsize=10)
        else:
            ax.text(0, -1.69, r'$\odot$  $+z$ 垂直纸面向外',
                    ha='center', va='center', fontsize=9)
        ax.set(xlim=(-1.55, 1.62), ylim=(-1.89, 1.54), aspect='equal')
        ax.axis('off')
    fig.subplots_adjust(left=.02, right=.98, top=.94, bottom=.07, wspace=.15, hspace=.29)
    fig.text(.5, .015, '灰线：未受扰动的圆环　　蓝实线、虚线：相差半个周期的两种形状',
             ha='center', fontsize=9, color=GRAY)
    finish(fig, 'six-polarizations')


if __name__ == '__main__':
    orbital_elements()
    polarizations()
