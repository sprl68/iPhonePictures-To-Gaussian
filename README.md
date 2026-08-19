# iPhone Pictures → Gaussian Splat 🏖️

**Un castillo de arena real, construido por dos niños en una playa de San Diego, reconstruido en 3D a partir de 13 fotos de iPhone (~24 mm).** El resultado es un Gaussian Splat reconocible y una malla sólida imprimible — todo el cómputo en local sobre **AMD Radeon RX 7900 XTX / ROCm / Nobara Linux** (sin CUDA).

![Hero render — golden hour](03_render_y_video/hero_golden_1080p.png)

![Turntable 360°](03_render_y_video/turntable_preview.gif)

![Gaussian Splatting](https://img.shields.io/badge/Gaussian_Splatting-Brush-8A2BE2)
![Blender](https://img.shields.io/badge/Blender-5.1-E87D0D?logo=blender&logoColor=white)
![AMD ROCm](https://img.shields.io/badge/GPU-AMD_RX_7900_XTX_/_ROCm-ED1C24?logo=amd&logoColor=white)
![repo size](https://img.shields.io/github/repo-size/sprl68/iPhonePictures-To-Gaussian)

---

## TL;DR del proceso

13 fotos → limpieza de personas (inpaint + máscaras) → **inicialización densa con redes neuronales** (VGGT/DUSt3R/MASt3R, todas sobre ROCm) → entrenamiento del **Gaussian Splat con Brush** → extracción de nube → **malla sólida watertight** (Poisson + solidify) → UV + textura de arena PBR → **turntable golden hour** con eje vertical derivado de las cámaras.

El desbloqueo clave: la fotogrametría clásica (COLMAP) solo registró **6 de 13** cámaras y producía splats "aguja". Sembrar el entrenamiento con una **nube densa** (cientos de miles de puntos de superficie en vez de los ~7k del SfM disperso) fue lo que hizo aparecer un castillo limpio y reconocible.

> 📄 **Lee el reporte completo (con la historia, los intentos fallidos y las métricas):**
> [`07_reporte/REPORTE_castillo_3D.md`](07_reporte/REPORTE_castillo_3D.md) · versión HTML autocontenida: [`07_reporte/REPORTE_castillo_3D.html`](07_reporte/REPORTE_castillo_3D.html)

---

## Qué hay aquí

| Carpeta | Contenido |
|---|---|
| **[01_SPLAT_final/](01_SPLAT_final/)** | El Gaussian Splat final: `castillo_splat_SUPERSPLAT.*` (el más limpio) y `castillo_splat_BEST.*` — `.splat` + `.ply` |
| **[02_proyecto_blender/](02_proyecto_blender/)** | Proyecto Blender (`castillo_sculpt.blend`, packed) + malla sólida watertight + malla texturizada + textura UV |
| **[03_render_y_video/](03_render_y_video/)** | Hero render, turntables 360° (720p/1080p) y el GIF de portada |
| **[04_fotos_originales/](04_fotos_originales/)** | Las 13 fotos originales `IMG_1671–1683` + máscaras de personas |
| **[05_base_reconstruccion/](05_base_reconstruccion/)** | Lo mínimo para regenerar el splat: poses (Exp H), nubes densas de init (close/far/bridge) y el checkpoint crudo ganador |
| **[06_pipeline_scripts/](06_pipeline_scripts/)** | Scripts del pipeline ganador + `EXPERIMENT_LOG.md` (bitácora completa A–H) |
| **[07_reporte/](07_reporte/)** | El reporte publicable (`.md` + `.html` con imágenes embebidas) |

### Abrir el splat
Descarga un archivo de [`01_SPLAT_final/`](01_SPLAT_final/) y ábrelo en el visor web **[superspl.at/editor](https://superspl.at/editor)** (arrastra el `.splat` o el `.ply`). Es la forma más fiable de navegarlo de forma interactiva.

---

## Cómo se hizo (pipeline final)

1. **Limpieza de personas** — inpaint (OpenCV Telea) + máscaras RGBA de los niños en las 13 fotos.
2. **Init densa (ganador: Exp H)** — VGGT sobre subconjuntos `cercano(6) + lejano(7) + puente(bridge)`, alineados a las poses de COLMAP (Umeyama, residual 0.014–0.018), fusionados en ~306k puntos densos.
3. **Splat (Brush, WGPU/Vulkan sobre AMD)** — init densa + regularización de escala suave + máscaras; punto dulce ~9–12k pasos.
4. **Malla** — Screened Poisson sobre la nube densa → solidificación por heightfield a un sólido cerrado (**0 aristas abiertas**, imprimible).
5. **Textura** — UV planar + textura proyectada desde las fotos.
6. **Material + luz** — arena PBR (roughness alto, bump de grano, SSS cálido) + iluminación golden hour.
7. **Turntable** — órbita 360° con el **eje vertical derivado de las poses de cámara** (no del bounding-box).

---

## Limitaciones honestas

- **Hueco de captura de ~112°.** Entre los dos grupos de fotos queda un arco de la escena que nadie fotografió; ese lado del castillo tiene datos débiles. Ningún algoritmo inventa geometría que las fotos no capturaron.
- **Relieve bajo.** La nube es un slab delgado: el castillo es genuinamente poco profundo, así que la torre-cono real "no sube" tanto como en la foto.
- **Textura suavizada.** El Poisson convierte el detalle fino de arena goteada en bumps suaves. Es una buena malla base para VFX/escultura, no un escaneo métrico.
- Las fotos inpaint de 48 MP (~780 MB) **no se incluyen** en el repo por tamaño; son regenerables desde `04_fotos_originales/` + máscaras con los scripts de `06_pipeline_scripts/`.

---

## Hardware y stack

- **GPU:** AMD Radeon RX 7900 XTX (24 GB, `gfx1100`) · **ROCm** · **Nobara Linux** (base Fedora).
- **Software:** PyTorch `2.5.1+rocm6.2`, Brush (Rust/WGPU), Blender 5.1.1 (Cycles-HIP), Open3D / pymeshlab / trimesh.
- Corren en ROCm: DUSt3R, MASt3R, VGGT, deep-image-matching (SuperPoint+LightGlue, RoMa), Brush, Blender. **No** corre lo atado a CUDA (gsplat, InstantSplat).

---

*Proyecto personal de Santiago (post / VFX). Un castillo de arena que la marea ya se llevó, pero que sigue existiendo en 3D.*
