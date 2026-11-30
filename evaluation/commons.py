"""Funciones comunes para evaluar las corridas de StereoLoopDetector.

- Carga de resultados: el .yml que escribe el detector (formato OpenCV FileStorage).
- Carga de ground truth: csv de poses `id,x,y,0,0,0,0` sin header, una fila por imagen (x, y en metros en un plano
  local; las 4 últimas columnas son ceros que pide demo_stereo), y la pose de la cámara izquierda de cada imagen,
  armada con las extrínsecas de cada dataset (FieldSAFE: heading_<seq>.csv + static_tf.xml; Rosario: gt_<seq>.csv +
  kalibr).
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


def _rot_z(angle):
    """Rotaciones alrededor de z, una por ángulo: (n, 3, 3), o (3, 3) para un escalar."""
    c, s = np.cos(angle), np.sin(angle)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.moveaxis(np.array([[c, -s, z], [s, c, z], [z, z, o]]), [0, 1], [-2, -1])


def _rot_ypr(yaw, pitch, roll):
    """R = Rz(yaw) Ry(pitch) Rx(roll): la convención de los argumentos de static_transform_publisher."""
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    return _rot_z(yaw) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def _quat_to_rot(q):
    """Cuaterniones (n, 4) en orden x, y, z, w -> rotaciones (n, 3, 3)."""
    x, y, z, w = q.T
    return np.moveaxis(np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]), [0, 1], [-2, -1])


# FieldSAFE: static_tf.xml del repo del dataset (github.com/mikkelkh/FieldSAFE, ros/src/demo/launch/static_tf.xml),
# calibración estéreo "after crash on beginning of 2016-10-25-11-09-42.bag", válida para todas las sesiones usadas.
# Todo en upper_link_frame, la barra superior del bastidor donde van el GPS, la Velodyne y la cámara.
FS_HEADING_YAW = 1.504716327  # upper_link_frame -> RTK_GPS_HEADING (antenas de heading desalineadas atan(4.5/68))
FS_R_UPPER_CAM = _rot_z(np.pi / 2) @ _rot_ypr(-1.530826981634158, 0.001705724142480, -1.817841742321206)
FS_LEVER = (np.array([0.655, 0.14, 0.008 + 0.09081])  # upper -> velodyne_base -> velodyne
            + _rot_z(np.pi / 2) @ [-0.062756136059761, 0.436231642961502, -0.318481832742691]  # -> cámara izquierda
            - np.array([0.02, 0, 0.12]))  # menos upper -> RTK_GPS: antena de posición -> cámara

# Rosario: calibration/kalibr_ir_stereo_imu.tar.gz -> aprilgrid_calib_2-camchain-imucam.yaml, cam0 (infra1).
# x_cam = R x_imu + t; el GT de MINS es la pose del IMU de la RealSense.
RO_T_CAM_IMU = np.array([
    [0.9999922359986663, 0.003895210728276831, 0.0005960501409061842, 0.004391842501207411],
    [-0.0038981486564416577, 0.9999798525515381, 0.005009883038220819, -0.019334981630306957],
    [-0.0005765235818587996, -0.005012167633538173, 0.999987272817096, -0.027490244672270063],
    [0.0, 0.0, 0.0, 1.0]])


def load_camera_poses(prepared, seq, xy):
    """Pose de la cámara izquierda de cada imagen en el mundo, (R_wc (n, 3, 3), c (n, 3)), o None si el dataset no
    trae orientación. R_wc lleva vectores del marco óptico de la cámara (x derecha, y abajo, z adelante) al mundo
    (x, y como en `xy`, z arriba) y c es el centro de la cámara.

    - FieldSAFE (`heading_<seq>.csv`, `id,yaw`): el yaw es ENU, π/2 − rumbo de `$GPHDT`, y el marco
      RTK_GPS_HEADING queda a yaw − π/2 (en el repo del dataset: 3π/2 − rumbo, más el yaw_offset de π/2 de
      navsat_transform). El resto sale de static_tf.xml. El GPS no da roll ni pitch: se supone el tractor
      nivelado (campo plano); la cámara sí queda inclinada ~14° hacia abajo, como está montada.
    - Rosario (`gt_<seq>.csv`, `id,t,x,y,z,qx,qy,qz,qw`): pose del IMU según MINS, compuesta con la extrínseca
      IMU -> cámara de kalibr. Es exacta en 3D.
    """
    prepared = Path(prepared)
    heading, gt = prepared / f'heading_{seq}.csv', prepared / f'gt_{seq}.csv'
    if heading.exists():
        yaw = np.loadtxt(heading, delimiter=',', ndmin=2)[:, 1]
        assert len(yaw) == len(xy), f'{len(yaw)} yaws para {len(xy)} poses'
        R_wu = _rot_z(yaw - np.pi / 2 - FS_HEADING_YAW)  # mundo <- upper_link_frame
        return R_wu @ FS_R_UPPER_CAM, np.c_[xy, np.zeros(len(xy))] + R_wu @ FS_LEVER
    if gt.exists():
        g = np.loadtxt(gt, delimiter=',', ndmin=2)
        assert len(g) == len(xy), f'{len(g)} poses en gt para {len(xy)} en poses'
        R_wi = _quat_to_rot(g[:, 5:9])
        R_ci, t_ci = RO_T_CAM_IMU[:3, :3], RO_T_CAM_IMU[:3, 3]
        return R_wi @ R_ci.T, g[:, 2:5] + R_wi @ (-R_ci.T @ t_ci)
    return None


def travelled(xy):
    """Camino recorrido [m] desde la primera imagen hasta cada una.

    Un loop es "con robot detenido" si travelled[q] − travelled[m] < STOPPED_PATH_M.
    """
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])


def translation_errors(xy, q, m, t_est, cam=None, min_rel_dist_m=MIN_REL_DIST_M):
    """Error de traslación de cada loop contra el ground truth.

    El PnP da X_q = R X_m + t, así que −t es el desplazamiento match → query visto desde la cámara del query
    (x derecha, y abajo, z adelante). Con `cam` (de `load_camera_poses`), el GT de ese mismo desplazamiento es
    Δ_cam = R_wc[q]ᵀ (c[q] − c[m]): el movimiento del centro de la cámara (con el brazo de palanca respecto del
    GPS o del IMU) en los ejes de la cámara del query, en 3D.

    Devuelve un dict de arrays (n_loops,):
    - `gt_dist`: ‖xy[q] − xy[m]‖ [m], distancia planar del GT; `est_dist`: ‖t‖ [m];
    - `scalar`: |‖t‖ − gt_dist| [m], compara solo los largos;
    - `cam_dist`: ‖Δ_cam‖ [m], lo que se movió la cámara;
    - `vec`: ‖−t − Δ_cam‖ [m];
    - `rel`: vec / cam_dist, NaN si cam_dist < `min_rel_dist_m` (con el robot quieto el cociente no tiene sentido);
    - `angle`: ángulo [°] entre −t y Δ_cam, NaN con la misma condición;
    - `gt_cam`: Δ_cam, (n_loops, 3).
    Sin `cam`, todos menos `gt_dist`, `est_dist` y `scalar` son NaN.
    """
    gt_dist = np.linalg.norm(xy[q] - xy[m], axis=1)
    est_dist = np.linalg.norm(t_est, axis=1)
    out = dict(gt_dist=gt_dist, est_dist=est_dist, scalar=np.abs(est_dist - gt_dist))
    if cam is None:
        nan = np.full(len(q), np.nan)
        return out | dict(cam_dist=nan, vec=nan, rel=nan, angle=nan, gt_cam=np.full((len(q), 3), np.nan))

    R_wc, c = cam
    gt_cam = np.einsum('nji,nj->ni', R_wc[q], c[q] - c[m])
    cam_dist = np.linalg.norm(gt_cam, axis=1)
    vec = np.linalg.norm(-t_est - gt_cam, axis=1)
    far = cam_dist >= min_rel_dist_m
    with np.errstate(invalid='ignore', divide='ignore'):
        rel = np.where(far, vec / cam_dist, np.nan)
        cos = (-t_est * gt_cam).sum(1) / (est_dist * cam_dist)
        angle = np.where(far, np.degrees(np.arccos(np.clip(cos, -1, 1))), np.nan)
    return out | dict(cam_dist=cam_dist, vec=vec, rel=rel, angle=angle, gt_cam=gt_cam)
