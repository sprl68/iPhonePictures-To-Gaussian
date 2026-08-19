# De un castillo de arena a un modelo 3D — reconstrucción fotogramétrica sobre AMD/ROCm

*Proyecto personal de Santiago (post / VFX). Reconstrucción 3D de un castillo de arena real, construido por sus dos hijos en una playa de San Diego, a partir de 13 fotos de iPhone. Todo el cómputo corrió en local: **AMD Radeon RX 7900 XTX (24 GB, gfx1100), ROCm, Nobara Linux**.*

---

## TL;DR

A partir de solo 13 fotos de un castillo de arena real conseguimos un **Gaussian Splat reconocible** y una **malla 3D sólida (watertight, imprimible)** con textura de arena y un turntable 360° con iluminación *golden hour*. El camino no fue directo: la fotogrametría clásica (COLMAP) solo registró 6 de 13 cámaras y los métodos generativos (TRELLIS) colapsaron; el desbloqueo fue usar **inicialización densa por redes neuronales (VGGT/DUSt3R/MASt3R)** alimentando el entrenamiento del splat con **Brush sobre ROCm**. Es un resultado honesto, con una limitación real que ningún algoritmo arregla: las fotos dejan un hueco de cobertura de ~112°.

![Hero render — golden hour](report_images/hero_golden_1080p.png)

---

## La historia (resumen accesible)

Dos niños construyeron un castillo de arena en la playa. Antes de que la marea se lo llevara, se tomaron 13 fotos con un iPhone dando la vuelta alrededor. La pregunta fue: **¿se puede convertir eso en un modelo 3D de verdad?** No un render inventado, sino una reconstrucción fiel de *ese* castillo.

La respuesta corta es que sí, pero con matices. La arena es el peor sujeto posible para la fotogrametría —es una superficie de baja textura, granular y sin bordes definidos— y 13 fotos son muy pocas. Aun así, con las herramientas correctas se obtiene:

- Un **splat gaussiano** que, visto desde ángulos que el modelo nunca entrenó, muestra un castillo claramente reconocible: torres escalonadas, el foso, el túnel/arco, la textura de arena goteada.
- Una **malla sólida cerrada** derivada del splat, texturizada e iluminada, lista para VFX o impresión 3D.
- Un **turntable 360°** con material de arena PBR y luz de atardecer.

![Splat renderizado desde una vista real (IMG_1671)](report_images/splat_BEST_render_IMG_1671.png)

---

## El reto

- **13 fotos, iPhone, ~24 mm equivalente.** Tomadas en dos tandas (un grupo cercano rodeando el castillo y un grupo más lejano).
- **Hueco angular de ~112°.** Entre los dos grupos de fotos queda un arco de la escena que nadie fotografió. Ese lado del castillo simplemente no tiene datos.
- **Arena = baja textura.** Los detectores de puntos clásicos apenas encuentran correspondencias fiables en superficies granulares uniformes.
- **Personas en las fotos.** Los niños aparecen en varias tomas y hay que quitarlos para que no contaminen la reconstrucción.

Esta combinación (pocas vistas + hueco de cobertura + material difícil) es precisamente donde la fotogrametría tradicional se rompe.

---

## Qué NO funcionó (y por qué)

Vale la pena documentar los caminos sin salida, porque explican por qué el pipeline final es como es.

**COLMAP puro — 6/13 cámaras.** La fotogrametría estándar (SIFT + matching + SfM incremental) solo logró registrar 6 de las 13 fotos. En arena de baja textura no hay suficientes correspondencias robustas, y el grupo lejano quedó fuera. Con la mitad de las cámaras perdidas, no hay reconstrucción utilizable.

**TRELLIS (generativo) — colapso.** Los modelos generativos de imagen-a-3D asumen objetos compactos con volumen. Un castillo de arena es un relieve bajo y extenso sobre un plano; TRELLIS colapsó la geometría en vez de respetar el terreno de bajo relieve.

**Splats "aguja" (needle splats).** Entrenar Gaussian Splatting directamente sobre la nube *sparse* de COLMAP producía gaussianas alargadas tipo aguja (hasta 93% de la nube), un erizo de picos sin superficie. La causa raíz era la **inicialización sparse**: sin suficientes puntos de superficie, el optimizador estira las gaussianas para cubrir vacíos.

**El falso "mush" de rendering.** Durante un tiempo pareció que la reconstrucción entera fallaba: el visor web (antimatter15, self-contained HTML) mostraba una papilla de picos desde cualquier ángulo. Resultó que **la reconstrucción estaba bien**; el problema era la conversión al visor web y el renderizado headless por *software* (swiftshader), poco fiable. Cuando miramos los renders propios de Brush sobre vistas *held-out*, apareció un castillo nítido. **Lección: valida con el renderer real, no con un visor headless por software.**

---

## El breakthrough: inicialización densa sobre ROCm

El cambio de juego fue dejar de depender de la nube sparse de COLMAP y **sembrar el splat con una nube densa generada por redes de estéreo/multivista feed-forward**: DUSt3R, MASt3R y VGGT. Estas redes predicen mapas de puntos densos por imagen (cientos de miles de puntos de superficie) en vez de los ~7k puntos dispersos del SfM clásico, y —clave para este proyecto— **las tres corren en la GPU AMD vía PyTorch/ROCm**.

Con una init densa (~100k+ puntos de superficie por subconjunto), el optimizador de Brush ya no tiene que estirar gaussianas para rellenar vacíos: se asientan sobre la superficie y el castillo se reconstruye limpio. Las gaussianas "aguja" desaparecen y las vistas *held-out* muestran estructura real.

---

## El pipeline final, paso a paso

1. **Limpieza de personas.** Inpainting de los niños en las 13 fotos (OpenCV Telea) + máscaras RGBA por imagen, para que ni la nube densa ni el splat gasten capacidad en las personas.
2. **Inicialización densa (ganador: Exp H).** VGGT feed-forward sobre las fotos inpaintadas en tres subconjuntos —**cercano (6) + lejano (7) + un puente (bridge) que solapa ambos grupos**— produciendo ~100k puntos cada uno. Los tres se alinean al marco de 13 poses de COLMAP (Umeyama, residual 0.014–0.018) y se fusionan en **~306k puntos densos** de init.
3. **Entrenamiento del splat (Brush, ROCm/WGPU/Vulkan).** Recipe probada: init densa + regularización de escala suave + máscaras de personas, con exports/eval cada 3k pasos. El **punto dulce es ~9–12k pasos**; sobre-entrenar reintroduce wisps.
4. **Splat → nube coloreada.** Se extraen los centros de las gaussianas ganadoras como nube de puntos con color, recortada al castillo.
5. **Malla watertight.** Screened Poisson sobre la nube densa limpia → superficie orgánica; luego solidificación por *heightfield/extrusión* a un sólido cerrado (**0 aristas abiertas**, imprimible). Se evitó el voxel-remesh sin límites de Blender (colgó la máquina a 49M caras/27 GB en un intento previo).
6. **UV + textura.** Unwrap planar y textura **proyectada desde las fotos** para máxima nitidez en la cara superior.
7. **Material de arena PBR + golden hour.** Metallic 0, roughness alto, bump procedural de grano, SSS cálido sutil, variación seco/húmedo; iluminación de atardecer (sol bajo cálido + fill frío + rim), exposición y tonemapping Filmic para no quemar las altas luces.
8. **Turntable 360° con up derivado de las cámaras.** El eje vertical **no** se estima por bounding-box (eso mostraba el castillo tumbado o desde abajo), sino promediando el "arriba de imagen" de las poses reales de cámara. Verificación obligatoria contra una foto real antes de renderizar el 360 completo.

**Verificación (render vs. foto real, IMG_1671):**

![Verificación splat/malla contra foto real](report_images/verify_sbs_IMG_1671.png)

**Cierre de huecos de la malla (ángulos problemáticos az130 / az220):**

![Huecos cerrados — az130](report_images/holesfixed_az130.png)
![Huecos cerrados — az220](report_images/holesfixed_az220.png)

**Malla-desde-splat, comparación frontal:**

![Malla desde splat — comparación frontal](report_images/meshsplat_sbs_frontal.png)

**Frame de muestra del turntable golden hour:**

![Turntable — frame de muestra](report_images/turntable_golden_sample_frame.png)

---

## Validación: ¿una base de matching mejor cambiaría algo? (experimento DIM)

Como cierre, probamos **deep-image-matching (DIM, 3DOM-FBK)** como base alternativa de SfM/matching, para ver si superaba a MASt3R. Corrió entero sobre ROCm.

| Config | Cámaras registradas | Nº puntos | Nota cualitativa |
|---|---|---|---|
| COLMAP puro (histórico) | **6 / 13** | sparse | Falla en arena de baja textura |
| **MASt3R (base usada)** | **13 / 13** | **~2.14 M densos** | Nube densa con forma; base del entregable |
| DUSt3R | 13 / 13 | ~2.1 M densos | Equivalente a MASt3R |
| DIM · SuperPoint+LightGlue | 13 / 13 | 1 477 | Poses buenas (reproj 1.18 px), nube muy rala |
| DIM · RoMa (denso) | 13 / 13 | 6 519 | Corre entero en ROCm en <3 min; nube rala, sin forma |

![DIM SuperPoint+LightGlue — nube sparse](report_images/DIM_splg_cloud_3q.png)
![DIM RoMa — nube (vista superior)](report_images/cloud_roma_top.png)

**Veredicto honesto:** las tres bases modernas registran las 13 cámaras y aplastan a COLMAP puro (6/13). Pero como **generador de nube 3D densa** para el pipeline de splat/malla, **DIM no supera a MASt3R**: su salida nativa vía pycolmap es sparse (1.4k–6.5k puntos triangulados), frente a los ~2.14M densos de MASt3R que sí capturan la geometría. RoMa era el candidato con más potencial por su matching denso y confirmamos que **sí corre completo en la GPU AMD**, pero pycolmap solo triangula los puntos multivista consistentes y —con el hueco de captura— eso deja track length ~2.5 y una nube pobre.

---

## Limitaciones honestas

- **El hueco de captura de ~112° es un límite físico de las fotos, no del software.** Ningún matcher ni red neuronal inventa geometría de un lado que nadie fotografió. Ahí la reconstrucción es blanda/soft y los bordes se apoyan en una sola vista.
- **Relieve bajo.** La nube es un slab delgado (desviación de grosor 0.027 vs. 0.32 en plano): el castillo es genuinamente poco profundo, así que la torre-cono real "no sube" tanto como en la foto. Añadir altura fiel exigiría trabajo manual emparejando rasgos concretos, no una fórmula.
- **Textura de goteo suavizada.** El Poisson convierte el detalle fino de arena goteada en bumps suaves. Es una buena malla base para escultura/retopo en VFX, no un escaneo métrico nítido.
- **No-determinismo de Brush en ROCm.** Corridas idénticas daban resultados algo distintos (limpio vs. wispy). La init enmascarada + bridge de Exp H hizo el resultado **fiable** (ambas corridas limpias), en vez de una lotería.

---

## Aprendizajes clave (accionables)

- **Para pocas vistas / baja textura, la init densa (DUSt3R/MASt3R/VGGT) le gana a la nube sparse de SfM** como semilla del Gaussian Splatting. Es el factor #1.
- **Valida con el renderer nativo o un visor fiable (SuperSplat), nunca con render headless por software.** Casi descartamos una reconstrucción buena por un artefacto de visor.
- **Un subconjunto "puente" que solape grupos de cámaras** estabiliza la fusión de nubes densas y reduce la varianza entre corridas.
- **El eje "arriba" para turntables sácalo de las poses de cámara**, no del bounding-box ni del plano de suelo.
- **La métrica needle% es engañosa** (subía a 95% mientras los renders mejoraban *y* empeoraban): juzga por renders held-out, no por proxies.
- **En AMD/ROCm funciona más de lo esperado**: DUSt3R, MASt3R, VGGT, DIM (SuperPoint+LightGlue y RoMa), Brush (WGPU) y Blender Cycles-HIP. Lo que **no** corre es lo atado a CUDA/nvcc (gsplat, InstantSplat).

---

# Apéndice técnico

### Hardware y entorno
- **GPU:** AMD Radeon RX 7900 XTX, 24 GB, `gfx1100`.
- **OS:** Nobara Linux (base Fedora).
- **Stack:** PyTorch `2.5.1+rocm6.2`; Blender `5.1.1` (Cycles-HIP / Workbench / EEVEE headless); Brush (Rust/WGPU/Vulkan); Open3D 0.19, trimesh, pymeshfix, pymeshlab, scikit-image; pycolmap 4.1.1.

### Configuración ganadora — Exp H (del EXPERIMENT_LOG.md)
- **Preproceso:** inpainting de personas en las 13 fotos (OpenCV Telea) + máscaras RGBA.
- **Init densa:** VGGT feed-forward sobre inpaintadas en `cercano(6) + lejano(7) + bridge(1674–1680)` → 3 × ~100k puntos.
- **Alineación:** Umeyama de los 3 subconjuntos al marco de 13 poses `ba2` de COLMAP, residual **0.014–0.018**; fusión → **~306k puntos** de init densa.
- **Entrenamiento Brush:** init densa, `scale-loss 8e-6`, `growth-thresh 3e-5`, máscaras de personas, tope 15k pasos, export/eval cada 3k, **2 corridas (r1, r2)**.
- **Ganador:** `exp_H/r2 @ 12000`. Held-out: BACK (IMG_1679) = castillo escalonado completo (torre central + pozo, anillo de foso, cámaras, muro conector, textura nítida), wisps solo como bruma tenue en esquina; FRONT (IMG_1671) limpio con playa+cielo.
- **Progresión del lado BACK:** Exp C (mush/wispy) → Exp D (superficie limpia, menos completa) → **Exp H (limpio Y completo)**.

### Métricas de matching/SfM (experimento DIM)
- COLMAP puro: **6/13** cámaras.
- MASt3R: **13/13**, ~**2.14M** puntos densos (base del entregable). DUSt3R: 13/13, ~2.1M.
- DIM SuperPoint+LightGlue: **13/13**, **1 477** puntos, reproj **1.18 px**, track medio **2.48**.
- DIM RoMa: **13/13**, **6 519** puntos, reproj **1.157 px**, track medio **2.498** (máx 5). Pipeline completo en **175 s** (matching 158 s + export 0.4 s + LoftrRomaToMultiview 6.6 s + reconstrucción 10.1 s).

### Malla
- Screened Poisson (pymeshlab, `depth 10`, samples-per-node 3) sobre nube densa limpia recortada al castillo (R≈1.1, ~291k pts), normales k20, crop por densidad p15, remove-small-components, close-holes, Taubin, decimate → V≈357k / F≈714k.
- Solidificación a watertight por heightfield/extrusión → sólido cerrado, **0 aristas abiertas** (~498k caras). Colores por KDTree desde la nube. Export GLB/OBJ/PLY/STL.

### Comandos y notas ROCm/AMD (los "fixes" que costaron tiempo)
- **Brush + cwd:** el cache de autotune de cubecl se escribe relativo al CWD; hay que ejecutar con `cd .../deepdive` y `HOME=/home/sprl` o Brush entra en pánico (cache_file NotFound → crash de burn fusion). El path HIP de torch no se ve afectado.
- **DUSt3R/MASt3R en ROCm:** usar el fallback pure-PyTorch para RoPE (evita kernels CUDA).
- **DIM en ROCm:** fijar `kornia==0.7.3` (0.8.x rompe `kornia.utils.grid.create_meshgrid`); renombrar imágenes `.jpeg` → `.jpg` (DIM ignora `.jpeg`); usar `--strategy bruteforce` (no `exhaustive`), `-f` para no bloquear en el prompt interactivo, `--dir` con ruta **absoluta**, y `--camera_options .../cameras.yaml`. Ejemplo:
  ```
  python -m deep_image_matching --dir /abs/scene \
    --pipeline roma --strategy bruteforce --quality medium -f \
    --camera_options /abs/config/cameras.yaml
  ```
- **Blender:** derivar el eje up de las poses (`up = normalize(mean(-R[:,1]))`, corregido hacia el centroide de cámaras); cámara desde pose OpenCV: `matrix_world = pose @ diag(1,-1,-1,1)`. **Evitar** el voxel-remesh sin límites (colgó la máquina a 49M caras / 27 GB); usar métodos acotados (heightfield/decimate) con timeouts.
- **No corre en ROCm:** gsplat / InstantSplat (requieren CUDA/nvcc).

### Entregables principales (`recon/final_deliverable/`)
- **Splats:** `castillo_splat_SUPERSPLAT.{splat,ply}` (recortado/reorientado upright), `castillo_splat_BEST.{splat,ply}`.
- **Malla:** `castle_solid_closed.glb`, `castle_textured.{obj,glb}` + `castle_texture.png`, `castle_solid.{stl,obj,ply}`.
- **Video/stills:** `castillo_turntable_golden_{1080p,720p}.mp4`, `hero_golden_1080p.png`, más los renders de validación en `report_images/`.
- **Registro:** `results/EXPERIMENT_LOG.md` (bitácora completa de experimentos A–H).

---

*Reconstrucción y documentación: Santiago. Un castillo de arena que la marea ya se llevó, pero que sigue existiendo en 3D.*
