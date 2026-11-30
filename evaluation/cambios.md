30 de Noviembre de 2026:
- El GT de la métrica vectorial ahora usa la pose completa de la cámara armada con las extrínsecas de cada dataset (`commons.load_camera_poses`), en vez de estimar la dirección de avance contra el GPS y suponer la cámara horizontal. FieldSAFE: heading del GPS de doble antena + `static_tf.xml` del repo del dataset (github.com/mikkelkh/FieldSAFE), con el tractor supuesto nivelado. Rosario: pose del IMU según MINS + `T_cam_imu` de kalibr (`calibration/kalibr_ir_stereo_imu.tar.gz`), exacta en 3D. Incluye el brazo de palanca y la inclinación de las cámaras (~14° hacia abajo en FieldSAFE, ~18° en Rosario), que antes se ignoraba: el GT tenía y = 0 en la cámara cuando en realidad la componente vertical es de 14–19 cm de mediana. En los loops en movimiento de 0,2–3 m de todas las corridas, la mediana del error vectorial baja de 29,1 a 15,6 cm en FieldSAFE y de 18,1 a 8,2 cm en Rosario. El error escalar no cambia.
- Notebooks de finalRuns con las cuatro métricas (escalar, vectorial, relativa y ángulo) y gráfico de componentes en 02_pnp_rectificado. Se borró `evaluation/translation_error.ipynb`, que duplicaba la métrica escalar.

29 de Noviembre de 2026:
- Nueva métrica de error de traslación vectorial en commons

4 de Octubre de 2026:
- El PnP de la verificación geométrica ahora usa los intrínsecos rectificados (las 3 primeras columnas de la matriz de proyección P izquierda) y sin distorsión, en vez de la K cruda + coeficientes de distorsión. Las imágenes y la triangulación están rectificadas, así que la K cruda introducía un sesgo en la traslación: con el robot detenido en FieldSAFE daba ‖t‖ ≈ 0.16 m cuando la verdad es ≈ 0 (fx 556 vs 581, 4 %). Con la K rectificada baja a ≈ 1 mm (arreglo traído de la branch claude).

28 de Septiembre de 2026:
- Se agregó el parámetro de frecuencia de imágenes a demoStereo (antes estaba hardcodeado en 10)
- Ahora se guardan los resultados de las corridas en un archivo de texto
- Se reemplazó el dislocal (no matchear contra las imágenes de los últimos 20 s) por una distancia mínima recorrida: solo se matchea contra imágenes desde las que el robot recorrió al menos `--min-distance` metros (parámetro obligatorio de demoStereo). La distancia se calcula sobre el plano xy con el archivo de poses, que hace de odometría de las ruedas.
- En el archivo de resultados se guardan también el vocabulario usado (`vocabulary`) y la distancia mínima (`min_travel_distance`).

