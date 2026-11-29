"""Funciones comunes para evaluar las corridas de StereoLoopDetector.

- Carga de resultados: el .yml que escribe el detector (formato OpenCV FileStorage).
- Carga de ground truth: csv de poses `id,x,y,ow,ox,oy,oz` sin header, una fila por imagen.
- Carga de orientación: yaw por imagen (FieldSAFE: heading_<seq>.csv; Rosario: cuaternión de gt_<seq>.csv).
- Cálculo de error: error de traslación de cada loop contra el ground truth, escalar (solo magnitudes) y
  vectorial (absoluto y relativo a la distancia GT).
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


def translation_errors(xy, q, m, t_est, stopped_path_m=STOPPED_PATH_M):
    """Error de traslación de cada loop: e = | ‖t_est‖ − ‖xy[q] − xy[m]‖ |.

    Se compara solo la magnitud porque el ground truth no tiene orientación y el detector descarta la
    rotación de PnP. Devuelve (err, stopped), donde `stopped` marca los loops en los que el robot recorrió
    menos de `stopped_path_m` metros entre match y query.
    """
    gt_dist = np.linalg.norm(xy[q] - xy[m], axis=1)
    err = np.abs(np.linalg.norm(t_est, axis=1) - gt_dist)
    cum_path = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    stopped = (cum_path[q] - cum_path[m]) < stopped_path_m
    return err, stopped


def load_yaw(prepared, seq, num_images=None):
    """Yaw [rad] de cada imagen, o None si el dataset no trae orientación.

    FieldSAFE: `heading_<seq>.csv` (`id,yaw`). Rosario: cuaternión de `gt_<seq>.csv`
    (`id,t,x,y,z,qx,qy,qz,qw`). El cero del yaw no tiene por qué coincidir con la dirección de avance:
    `forward_heading` lo calibra contra el GPS.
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
    if num_images is not None:
        assert len(yaw) == num_images, f'{len(yaw)} yaws para {num_images} imágenes'
    return yaw


def forward_heading(xy, yaw, step=20, min_move_m=0.5):
    """Dirección de avance [rad] de cada imagen en el marco de xy: yaw + un offset constante.

    El offset es la mediana de (dirección del desplazamiento GPS − yaw) en los tramos de `step` imágenes en
    los que el robot se movió más de `min_move_m`.
    """
    d = xy[step:] - xy[:-step]
    moving = np.linalg.norm(d, axis=1) > min_move_m
    offset = np.median(np.angle(np.exp(1j * (np.arctan2(d[moving, 1], d[moving, 0]) - yaw[:-step][moving]))))
    return yaw + offset


def translation_errors_vec(xy, heading, q, m, t_est, min_rel_dist_m=MIN_REL_DIST_M):
    """Error vectorial de traslación de cada loop, en el marco de la cámara del query.

    El PnP da X_q = R X_m + t, así que −t es el desplazamiento match → query visto desde el query
    (x derecha, y abajo, z adelante). El GT es xy[q] − xy[m] rotado con `heading[q]` (de `forward_heading`),
    con y = 0 porque el terreno es plano.

    Devuelve un dict de arrays (n_loops,):
    - `abs`: ‖−t − Δ_gt‖ [m];
    - `rel`: abs / ‖Δ_gt‖, NaN si ‖Δ_gt‖ < `min_rel_dist_m` (con el robot quieto el cociente no tiene sentido);
    - `angle`: ángulo [°] entre −t y Δ_gt en el plano del suelo (x, z), NaN con la misma condición;
    - `gt_cam`: Δ_gt en el marco de la cámara, (n_loops, 3).
    """
    d = xy[q] - xy[m]
    psi = heading[q]
    fwd = np.c_[np.cos(psi), np.sin(psi)]
    right = np.c_[np.sin(psi), -np.cos(psi)]
    gt_cam = np.c_[(d * right).sum(1), np.zeros(len(q)), (d * fwd).sum(1)]
    pred = -np.asarray(t_est, dtype=float).reshape(-1, 3)
    gt_dist = np.linalg.norm(d, axis=1)
    err = np.linalg.norm(pred - gt_cam, axis=1)
    far = gt_dist >= min_rel_dist_m
    p, g = pred[:, [0, 2]], gt_cam[:, [0, 2]]
    with np.errstate(invalid='ignore', divide='ignore'):
        cos = (p * g).sum(1) / (np.linalg.norm(p, axis=1) * gt_dist)
        rel = np.where(far, err / gt_dist, np.nan)
    angle = np.where(far, np.degrees(np.arccos(np.clip(cos, -1, 1))), np.nan)
    return dict(abs=err, rel=rel, angle=angle, gt_cam=gt_cam)
