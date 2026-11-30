"""Diagrama explicativo: error de traslación escalar contra el vectorial (los dos de commons.translation_errors),
sobre un loop real de Dinámica #1 (corrida 03)."""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch

EVAL = '/home/bruno/Desktop/tesina/StereoLoopDetectorFork/evaluation'
sys.path.insert(0, EVAL)
from commons import load_camera_poses, load_ground_truth, load_results, translation_errors  # noqa: E402

RUN = '03_distancia_minima_20m'
SEQ = '2016-10-25-11-41-21'
PREP = '/mnt/datalake/datasets/fieldsafe/prepared'
OUT = f'{EVAL}/finalRuns/{RUN}/translation_error_metrics.png'
QUERY = 1855  # loop con el largo casi bien y la dirección corrida ~45°

res, q, m, t = load_results(f'{EVAL}/finalRuns/{RUN}/fs_dynamic1_results.yml')
i = int(np.where(q == QUERY)[0][0])
qi, mi = q[i], m[i]
xy = load_ground_truth(f'{PREP}/poses_{SEQ}.csv', res['num_images'])
R_wc, c = load_camera_poses(PREP, SEQ, xy)
e = translation_errors(xy, q[[i]], m[[i]], t[[i]], (R_wc, c))

# GT en el marco de la cámara del query (x derecha, y abajo, z adelante), con las extrínsecas del dataset.
D = (c[qi] - c[mi])[:2]  # desplazamiento del centro de la cámara, vista desde arriba
fwd = R_wc[qi][:2, 2] / np.linalg.norm(R_wc[qi][:2, 2])  # ejes z y x de la cámara proyectados al suelo
right = R_wc[qi][:2, 0] / np.linalg.norm(R_wc[qi][:2, 0])
g = e['gt_cam'][0]
p = -t[i]  # X_q = R X_m + t  =>  -t es el desplazamiento match -> query en el marco del query

gn, pn = e['gt_dist'][0], e['est_dist'][0]
e_scalar, e_vec = e['scalar'][0], e['vec'][0]

SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
C_PRED, C_GT, C_ERR = '#2a78d6', '#eb6834', '#0b0b0b'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})


def arrow(ax, a, b, color, lw=2.4, ls='-', z=3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=16, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=z))


def style(ax, title):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_aspect('equal')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc='left', fontsize=11, color=INK, pad=10)


fig, axs = plt.subplots(1, 3, figsize=(16, 6.4), facecolor=SURF)

# --- 1. Cómo se arma el vector GT -----------------------------------------------------------------
ax = axs[0]
style(ax, '1. Vector GT: desplazamiento de la cámara\n    rotado al marco de la cámara del query')
O = np.zeros(2)
arrow(ax, O, D, C_GT)
L = 0.22
arrow(ax, D, D + L * fwd, INK2, lw=1.4)
arrow(ax, D, D + L * right, INK2, lw=1.4)
ax.text(*(D + L * fwd + np.array([0.03, 0])), 'z (adelante)', fontsize=9, color=INK2, ha='left', va='top')
ax.text(*(D + L * right * 1.08), 'x (derecha)', fontsize=9, color=INK2, ha='right', va='top')
pz = (D @ fwd) * fwd
ax.plot(*np.c_[O, pz], color=C_GT, lw=1, ls=':')
ax.plot(*np.c_[pz, D], color=C_GT, lw=1, ls=':')
ax.scatter(*O, s=60, color=INK2, zorder=5)
ax.scatter(*D, s=60, color=INK, zorder=5)
ax.text(*(O + np.array([0.03, -0.04])), f'match\n(m={mi})', fontsize=9, color=INK2, va='top')
ax.text(*(D + np.array([-0.03, 0.04])), f'query (q={qi})', fontsize=9, color=INK, ha='right', va='bottom')
ax.text(*(D / 2 + np.array([0.02, 0.06])), 'Δ = c[q] − c[m]', fontsize=9, color=INK, ha='left', va='bottom')
ax.set_xlabel('este [m] (relativo al match)')
ax.set_ylabel('norte [m]')
lo = min(D.min(), 0) - 0.3
hi = max(D.max(), 0) + 0.35
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.text(0.02, 0.02, f'GT en la cámara = (x {g[0]:+.3f}, y {g[1]:+.3f}, z {g[2]:+.3f}) m\n'
                    f'c: centro de la cámara (GPS + extrínsecas de static_tf.xml);\n'
                    f'z < 0: el query quedó {abs(g[2]) * 100:.0f} cm detrás; y ≠ 0 porque la\n'
                    f'cámara mira {np.degrees(np.arcsin(-R_wc[qi][2, 2])):.0f}° hacia abajo',
        transform=ax.transAxes, fontsize=8.5, color=INK2, va='bottom')

# --- 2. Error escalar (el de ahora) --------------------------------------------------------------
lim = max(gn, pn) * 1.35
pxz, gxz = p[[0, 2]], g[[0, 2]]
ax = axs[1]
style(ax, '2. Ahora: se comparan solo los largos\n    e = | ‖t‖ − ‖Δ GT‖ |')
for r, c in [(gn, C_GT), (pn, C_PRED)]:
    ax.add_patch(Arc((0, 0), 2 * r, 2 * r, theta1=0, theta2=360, color=c, lw=1, ls='--', zorder=1))
arrow(ax, O, gxz, C_GT)
arrow(ax, O, pxz, C_PRED)
# El error es la distancia entre los dos círculos, medida sobre una recta cualquiera desde el origen.
u = np.array([-0.70710678, 0.70710678])
ax.plot(*np.c_[pn * u, gn * u], color=C_ERR, lw=3, solid_capstyle='butt', zorder=4)
ax.text(*((pn + gn) / 2 * u + np.array([-0.02, 0.03])), f'e = {e_scalar * 100:.1f} cm\n'
        f'= {e_scalar / gn * 100:.0f} % de ‖Δ GT‖', fontsize=9.5, color=INK, ha='right', va='bottom')
ax.text(*(gxz * 0.55 + np.array([0.02, 0])), f'Δ GT\n‖·‖ = {gn:.3f} m', fontsize=9, color=INK, ha='left')
ax.text(*(pxz * 0.6 + np.array([0.02, 0.0])), f't predicha\n‖·‖ = {pn:.3f} m', fontsize=9, color=INK, ha='left',
        va='bottom')
ax.text(0.02, 0.02, 'la dirección no importa: cualquier t sobre el\ncírculo azul daría el mismo error',
        transform=ax.transAxes, fontsize=8.5, color=INK2, va='bottom')
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel('x de la cámara (derecha) [m]')
ax.set_ylabel('z de la cámara (adelante) [m]')

# --- 3. Error vectorial ---------------------------------------------------------------------------
ax = axs[2]
style(ax, '3. Con vectores: se resta componente a componente\n    e = ‖t − Δ GT‖ / ‖Δ GT‖')
arrow(ax, O, gxz, C_GT)
arrow(ax, O, pxz, C_PRED)
arrow(ax, gxz, pxz, C_ERR, lw=2, z=4)
ang = e['angle'][0]
a0, a1 = sorted([np.degrees(np.arctan2(gxz[1], gxz[0])), np.degrees(np.arctan2(pxz[1], pxz[0]))])
ax.add_patch(Arc((0, 0), 0.16, 0.16, theta1=a0, theta2=a1, color=INK2, lw=1.2))
mid = np.radians((a0 + a1) / 2)
ax.text(0.12 * np.cos(mid), 0.12 * np.sin(mid), f'{ang:.0f}°', fontsize=9, color=INK2, ha='left', va='center')
ax.text(*(gxz * 0.55 + np.array([0.02, 0])), 'Δ GT', fontsize=9, color=INK, ha='left')
ax.text(*(pxz * 0.6 + np.array([0.02, 0.0])), 't predicha', fontsize=9, color=INK, ha='left', va='bottom')
ax.text(*((gxz + pxz) / 2 + np.array([0.03, -0.02])), 't − Δ GT', fontsize=9.5, color=INK, ha='left', va='top')
ax.text(0.02, 0.02, f'‖t − Δ GT‖ = {e_vec * 100:.1f} cm  →  e = {e["rel"][0] * 100:.0f} %, {ang:.0f}° (en 3D)\n'
                    f'(y, fuera del plano: t {p[1] * 100:+.1f} cm, GT {g[1] * 100:+.1f} cm)',
        transform=ax.transAxes, fontsize=8.5, color=INK2, va='bottom')
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_xlabel('x de la cámara (derecha) [m]')
ax.set_ylabel('z de la cámara (adelante) [m]')

for ax in axs:
    ax.legend(handles=[plt.Line2D([], [], color=C_GT, lw=2.4, label='Δ GT (GPS)'),
                       plt.Line2D([], [], color=C_PRED, lw=2.4, label='t predicha (PnP)'),
                       plt.Line2D([], [], color=C_ERR, lw=2.4, label='error')][:2 if ax is axs[0] else 3][:1 if ax is axs[0] else 3],
              loc='upper right', frameon=False, fontsize=9)

fig.suptitle(f'Error de traslación: escalar vs vectorial — loop q={qi} ↔ m={mi}, FieldSAFE Dinámica #1 '
             f'(panel 1 desde arriba; 2 y 3 en el plano x–z de la cámara)', x=0.01, ha='left', fontsize=12.5, color=INK)
fig.tight_layout()
fig.savefig(OUT, dpi=150, facecolor=SURF)
print(OUT, f'escalar {e_scalar:.3f} m ({e_scalar / gn:.2f}), vectorial {e_vec:.3f} m ({e["rel"][0]:.2f}), ang {ang:.0f}')
