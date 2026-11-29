"""Funciones comunes para evaluar las corridas de StereoLoopDetector.

- Carga de resultados: el .yml que escribe el detector (formato OpenCV FileStorage).
- Carga de ground truth: csv de poses `id,x,y,ow,ox,oy,oz` sin header, una fila por imagen, y la dirección de
  avance de cada imagen (FieldSAFE: heading_<seq>.csv; Rosario: cuaternión de gt_<seq>.csv).
- Cálculo de error: error de traslación de cada loop contra el ground truth, escalar (solo largos) y
  vectorial (absoluto, relativo a la distancia GT y ángulo).
"""
from pathlib import Path

import numpy as np
import yaml

STOPPED_PATH_M = 1.0  # si el robot recorrió menos que esto entre match y query, el loop es "con robot detenido"
MIN_REL_DIST_M = 0.2  # el error relativo y el ángulo solo se calculan si query y match están a más que esto


def load_opencv_yml(path):
    return yaml.safe_load(Path(path).read_text().split('---', 1)[1])


def load_results(path):
    """Carga los resultados del detector.

    Devuelve (res, q, m, t_est): el dict crudo del .yml, los ids de query y match de cada loop,
    y la traslación estimada por PnP de cada loop como array (n_loops, 3).
    """
    res = load_opencv_yml(path)
    q = np.array(res.get('loop_query_ids') or [], dtype=int)
    m = np.array(res.get('loop_match_ids') or [], dtype=int)
    keys = [f'loop_translation_{axis}' for axis in 'xyz']
    missing = [k for k in keys if k not in res]
    assert not missing, f'{path}: faltan {missing}'
    t_est = np.array([res[k] or [] for k in keys], dtype=float).T.reshape(-1, 3)
    return res, q, m, t_est


def load_ground_truth(path, num_images=None):
    """Carga el csv de poses y devuelve las posiciones planares xy (n_imagenes, 2), indexadas por id de imagen.

    Si se pasa `num_images`, verifica que haya una pose por imagen.
    """
    poses = np.loadtxt(path, delimiter=',', ndmin=2)
    assert (poses[:, 0] == np.arange(len(poses))).all(), 'se esperaba que el id de la pose coincida con la fila'
    if num_images is not None:
        assert len(poses) == num_images, f'{len(poses)} poses para {num_images} imágenes'
    return poses[:, 1:3]


def wrap(angle):
    """Ángulo [rad] llevado a (−π, π]."""
    return np.angle(np.exp(1j * angle))


def load_heading(prepared, seq, xy):
    """Dirección de avance [rad] de cada imagen en el marco de `xy`, o None si el dataset no trae orientación.

    El yaw sale de `heading_<seq>.csv` (FieldSAFE, `id,yaw`) o del cuaternión de `gt_<seq>.csv` (Rosario,
    `id,t,x,y,z,qx,qy,qz,qw`). Su cero no coincide con la dirección de avance, así que se le suma un offset
    constante: la mediana de (dirección del desplazamiento GPS − yaw) en los tramos de 20 imágenes en los que
    el robot se movió más de 0.5 m.
    """
    prepared = Path(prepared)
    heading, gt = prepared / f'heading_{seq}.csv', prepared / f'gt_{seq}.csv'
    if heading.exists():
        yaw = np.loadtxt(heading, delimiter=',', ndmin=2)[:, 1]
    elif gt.exists():
        qx, qy, qz, qw = np.loadtxt(gt, delimiter=',', ndmin=2)[:, 5:9].T
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy ** 2 + qz ** 2))
    else:
        return None
    assert len(yaw) == len(xy), f'{len(yaw)} yaws para {len(xy)} poses'
    d = xy[20:] - xy[:-20]
    moving = np.linalg.norm(d, axis=1) > 0.5
    return yaw + np.median(wrap(np.arctan2(d[moving, 1], d[moving, 0]) - yaw[:-20][moving]))


def travelled(xy):
    """Camino recorrido [m] desde la primera imagen hasta cada una.

    Un loop es "con robot detenido" si travelled[q] − travelled[m] < STOPPED_PATH_M.
    """
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])


def translation_errors(xy, q, m, t_est, heading=None, min_rel_dist_m=MIN_REL_DIST_M):
    """Error de traslación de cada loop contra el ground truth.

    El PnP da X_q = R X_m + t, así que −t es el desplazamiento match → query visto desde la cámara del query
    (x derecha, y abajo, z adelante). El GT es Δ = xy[q] − xy[m]; para compararlo componente a componente se
    rota al marco de la cámara con `heading[q]` (de `load_heading`), con y = 0 porque el terreno es plano.

    Devuelve un dict de arrays (n_loops,):
    - `gt_dist`: ‖Δ‖ [m]; `est_dist`: ‖t‖ [m];
    - `scalar`: |‖t‖ − ‖Δ‖| [m], compara solo los largos;
    - `vec`: ‖−t − Δ‖ [m], en 3D (incluye la componente vertical de t);
    - `rel`: vec / ‖Δ‖, NaN si ‖Δ‖ < `min_rel_dist_m` (con el robot quieto el cociente no tiene sentido);
    - `angle`: ángulo [°] entre −t y Δ en el plano del suelo (x, z), NaN con la misma condición;
    - `gt_cam`: Δ en el marco de la cámara, (n_loops, 3).
    Sin `heading`, `vec`, `rel`, `angle` y `gt_cam` son NaN.
    """
    d = xy[q] - xy[m]
    gt_dist = np.linalg.norm(d, axis=1)
    est_dist = np.linalg.norm(t_est, axis=1)
    out = dict(gt_dist=gt_dist, est_dist=est_dist, scalar=np.abs(est_dist - gt_dist))
    if heading is None:
        nan = np.full(len(q), np.nan)
        return out | dict(vec=nan, rel=nan, angle=nan, gt_cam=np.full((len(q), 3), np.nan))

    psi = heading[q]
    gt_cam = np.c_[d[:, 0] * np.sin(psi) - d[:, 1] * np.cos(psi), np.zeros(len(q)),
                   d[:, 0] * np.cos(psi) + d[:, 1] * np.sin(psi)]
    vec = np.linalg.norm(-t_est - gt_cam, axis=1)
    far = gt_dist >= min_rel_dist_m
    with np.errstate(invalid='ignore', divide='ignore'):
        rel = np.where(far, vec / gt_dist, np.nan)
        angle = np.where(far, np.degrees(np.abs(wrap(np.arctan2(-t_est[:, 0], -t_est[:, 2])
                                                     - np.arctan2(gt_cam[:, 0], gt_cam[:, 2])))), np.nan)
    return out | dict(vec=vec, rel=rel, angle=angle, gt_cam=gt_cam)
