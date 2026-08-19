# CASTILLO_FINAL

Reconstrucción 3D del castillo de arena (13 fotos → Gaussian Splat + malla) — todo lo esencial, plano y sin ruido.

**Empieza por:** `07_reporte/REPORTE_castillo_3D.html` (o `.md`) — la historia completa con imágenes.

## Contenido

| Carpeta | Qué hay |
|---|---|
| **01_SPLAT_final/** | El mejor Gaussian Splat. `castillo_splat_SUPERSPLAT.*` (recortado/upright, el más limpio) y `castillo_splat_BEST.*`. Abre el `.splat` en [SuperSplat](https://superspl.at) o el `.ply` en cualquier visor 3DGS. |
| **02_proyecto_blender/** | Proyecto Blender: `castillo_sculpt.blend` (packed, listo para abrir), malla sólida watertight `castle_solid_closed.glb`, malla texturizada `castle_textured.{obj,glb,mtl}` y la textura UV `castle_texture.png`. |
| **03_render_y_video/** | Entregables visuales: `hero_golden_1080p.png`, turntables 360° `turntable_golden_{1080p,720p}.mp4` y un frame de muestra. |
| **04_fotos_originales/** | Las 13 fotos originales (`IMG_1671–1683.jpeg`) + `mascaras/` (máscaras de personas usadas para limpiar la reconstrucción). |
| **05_base_reconstruccion/** | Lo mínimo para regenerar el splat: poses del experimento ganador (`poses_expH/`), imágenes inpaintadas (`imagenes_inpaint/`), las nubes densas de init por subconjunto (`init_densa_subsets/` close+far+bridge) y el checkpoint crudo ganador `splat_RAW_ganador_r2_12000.ply`. |
| **06_pipeline_scripts/** | Scripts del pipeline ganador (inpaint → init → splat → malla → textura → render/turntable) + `EXPERIMENT_LOG.md` (bitácora completa). |
| **07_reporte/** | El reporte publicable: `.md`, `.html` autocontenido (imágenes embebidas) y `report_images/`. |

## Ficha rápida
- **Ganador del splat:** Exp H — init VGGT enmascarado (close+far+bridge), corrida r2 @ 12k pasos.
- **Hardware:** AMD Radeon RX 7900 XTX (24 GB), ROCm, Nobara Linux.
- **Limitación honesta:** las 13 fotos dejan un hueco de cobertura de ~112°; ese lado del castillo tiene datos débiles.

*Nota: los intermedios (experimentos A–G, DIM, checkpoints, venvs, etc.) están en `../_ARCHIVE_to_delete/` a la espera de borrado. Aquí solo vive lo valioso.*
