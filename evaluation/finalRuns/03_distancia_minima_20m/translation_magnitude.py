import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EVAL = '/home/bruno/Desktop/tesina/StereoLoopDetectorFork/evaluation'
sys.path.insert(0, EVAL)
from commons import load_results, load_ground_truth  # noqa: E402

RUN = '03_distancia_minima_20m'
SEQ = '2016-10-25-11-41-21'
OUT = f'{EVAL}/finalRuns/{RUN}/translation_magnitude_dynamic1.png'

res, q, m, t = load_results(f'{EVAL}/finalRuns/{RUN}/fs_dynamic1_results.yml')
xy = load_ground_truth(f'/mnt/datalake/datasets/fieldsafe/prepared/poses_{SEQ}.csv', res['num_images'])
gt = np.linalg.norm(xy[q] - xy[m], axis=1)
pred = np.linalg.norm(t, axis=1)
err = np.abs(pred - gt)

SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
C_PRED, C_GT = '#2a78d6', '#eb6834'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [2.6, 1]}, facecolor=SURF)
for a in (ax, ax2):
    a.set_facecolor(SURF)
    a.grid(True, color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)

# Panel izquierdo: un loop por columna, en orden de query (tiempo). Segmento gris = error.
x = np.arange(len(q))
ax.vlines(x, np.minimum(pred, gt), np.maximum(pred, gt), color='#b9b8b2', lw=2, zorder=1)
ax.scatter(x, gt, s=46, marker='D', color=C_GT, edgecolor=SURF, lw=1.5, zorder=3, label='‖Δ GT‖ (GPS)')
ax.scatter(x, pred, s=52, marker='o', color=C_PRED, edgecolor=SURF, lw=1.5, zorder=4, label='‖t‖ predicha (PnP)')

# Separadores entre pasadas (saltos grandes de query id) y etiqueta con el rango de query ids.
breaks = np.r_[0, np.where(np.diff(q) > 50)[0] + 1, len(q)]
for i, (a0, a1) in enumerate(zip(breaks[:-1], breaks[1:])):
    if i:
        ax.axvline(a0 - 0.5, color=GRID, lw=1.2, ls='--', zorder=0)
    if a1 - a0 < 4:  # pasadas de 1-3 loops: sin rótulo, no hay lugar
        continue
    ax.text((a0 + a1 - 1) / 2, 1.02, f'q {q[a0]}–{q[a1 - 1]}', transform=ax.get_xaxis_transform(),
            ha='center', va='bottom', fontsize=8.5, color=INK2)

worst = int(np.argmax(err))
ax.annotate(f'q={q[worst]} ↔ m={m[worst]}\nGT {gt[worst]:.2f} m, PnP {pred[worst]:.2f} m',
            xy=(worst, gt[worst]), xytext=(worst - 9, gt[worst] - 0.1), fontsize=8.5, color=INK2,
            ha='right', va='center', arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.set_xlim(-1, len(q))
ax.set_xticks([])
ax.set_xlabel('loops detectados, en orden de query (cada columna = un loop; segmento gris = error)')
ax.set_ylabel('magnitud de la traslación [m]')
ax.set_ylim(0, max(gt.max(), pred.max()) * 1.08)
ax.legend(loc='upper left', frameon=False)

# Panel derecho: predicha vs GT, con la diagonal ideal.
lim = max(gt.max(), pred.max()) * 1.08
ax2.plot([0, lim], [0, lim], color=INK2, lw=1, ls='--', zorder=1)
ax2.text(lim * 0.97, lim * 0.93, 'ideal (y = x)', ha='right', fontsize=8.5, color=INK2)
a_fit, b_fit = np.polyfit(gt, pred, 1)
ax2.plot([0, lim], [b_fit, a_fit * lim + b_fit], color=C_PRED, lw=2, alpha=0.5, zorder=2)
ax2.text(lim * 0.97, a_fit * lim * 0.97 + b_fit - 0.16, f'ajuste: {a_fit:.2f}·GT + {b_fit:.2f}',
         ha='right', fontsize=8.5, color=INK2)
ax2.scatter(gt, pred, s=46, marker='o', color=C_PRED, edgecolor=SURF, lw=1.5, zorder=3)
ax2.set_xlim(0, lim)
ax2.set_ylim(0, lim)
ax2.set_aspect('equal')
ax2.set_xlabel('‖Δ GT‖ [m]')
ax2.set_ylabel('‖t‖ predicha [m]')

fig.suptitle(f'FieldSAFE Dinámica #1 ({SEQ}) — corrida {RUN}: {len(q)} loops, '
             f'error mediano {np.median(err) * 100:.1f} cm', x=0.01, ha='left', fontsize=12, color=INK)
fig.tight_layout()
fig.savefig(OUT, dpi=150, facecolor=SURF)
print(OUT)
