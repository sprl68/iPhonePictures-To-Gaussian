# Castillo splat — experiment log
Goal: best recognizable splat from fixed 13 sparse photos (two groups). Metric: needle% (agg>10) + honest real-WebGL read.

Baseline (original 4096/3M/13-view): needle 93.3%, real render = spiky mush from all angles. FAILED.

## Experiments

### INFRA NOTE
Brush cubecl autotune cache is written relative to CWD; must run with `cd /SharedStorage/AI/castillo_deepdive/deepdive` + HOME=/home/sprl or it panics (cache_file NotFound -> burn fusion crash). GPU HIP path (torch) unaffected. Recipe locked.

### Exp A — 6-close, 350k cap, scale-loss 1e-5, growth-thresh 1e-4, 15k steps
- 5k: N=6797 needle 74% (under-densified)
- 15k FINAL: N=15298 needle 93.2% smax_max=159  -> needles returned. FAILED. Config reg insufficient; sparse init is root cause.
expA cam2 = BLACK/empty (12819 splats, failed)

### BREAKTHROUGH — Exp B (VGGT dense init) + Brush OWN renderer
- VGGT feedforward on 6 close views -> 100k dense surface points (vs 7k sparse SfM).
- Brush trained on dense init: needle-metric high (92%) but that conflates flat disks.
- KEY: Brush's own eval renders (--eval-save-to-disk) show a RECOGNIZABLE SANDCASTLE (turrets, archway, sand, masked people). eval_2000 and eval_4000/IMG_1674 confirm.
- CONCLUSION: reconstruction is GOOD. The "spiky mush" was the antimatter15 web-viewer conversion + unreliable swiftshader headless rendering, NOT a failed reconstruction.
- Remaining: some wispy elongated gaussians; viewer needs fixing/replacing (verify via Brush renderer or SuperSplat, not headless swiftshader).

### FINAL — Exp B showcase (dense init, 6 close views, scale-loss 3e-6, 12k steps)
- Final PLY: 350,870 splats. Brush held-out eval renders at 4k/8k/12k = CLEAR RECOGNIZABLE SANDCASTLE (turrets, archway/tunnel, moat, drip texture, people masked).
- Cleaned PLY (prune true-needles max/mid>6, giants, floaters): 125,794 kept.
- Recipe that worked: VGGT feedforward dense init (~100k surface pts) + Brush (mild scale reg, ~1.2M cap) + RGBA person masks.

### VERDICT
Reconstruction: SUCCESS (recognizable castle from held-out views). Prior "mush" was viewer/rendering, not reconstruction.
Remaining limitation: sparse capture -> soft/blurry background + faint wisps in low-coverage regions; edges only 1-view.
Web viewer: antimatter15 self-contained HTML unreliable to verify headless (swiftshader). Recommend SuperSplat (superspl.at) with the PLY for reliable interactive viewing.

### Tried & results
- Baseline 13-view 3M/4096: needle 93%, mush. FAIL.
- Exp A 6-close sparse-init 350k + reg: under-densified then needled 93%, black render. FAIL.
- Exp B 6-close VGGT-DENSE-init 1.2M + mild reg: CASTLE. SUCCESS.

### Exp C — 13-view DENSE init (VGGT close 100k + VGGT far 18k, aligned to COLMAP ba2 frame via Umeyama, resid ~0.02)
- Merged dense init: 125k pts spanning both groups, 13 poses. Brush 12k steps, same recipe as Exp B.
- Final: N=684k, needle 93.9%, smax_max=86 (wispier than Exp B's 92%/40).
- Brush eval (held-out): CLOSE views (1671,1675) = castle HELD + slightly more background (dune/ocean), but WISPIER than Exp B. FAR views (1679,1683) = GRAY MUSH (far group too thin: 18k low-conf pts, 4 align cams).
- VERDICT: 13-view does NOT recover usable navigable beach context (far views mush) and adds wisps. Far group drags it toward mush as feared.
- DECISION: keep Exp B (6-view) as FINAL. Exp C kept in RESULT/expC_reference for comparison only.

### Exp D — 13-view DENSE init v2 (far densified 100k via VGGT conf1.5, merged 206k) + reg, 30k steps
- eval_6000 & eval_12000: castle BACK (held-out 1679) much MORE complete + cleaner than Exp C. Big win from denser far init.
- eval_30000: OVERFIT — wisps returned heavier + color artifacts. Longer training HURT. Sweet spot ~12k.
- Lesson: cap steps ~12k and/or stop densification early (growth-stop-iter). needle% metric useless (rose to 95% while renders improved then worsened).
- Miss: only exported PLY at 30k (lost the good 12k checkpoint). Fix in Exp E: frequent exports.

### Exp D/F/G — 13-view DENSE init v2 (far densified 100k) — CASTLE BACK RECOVERED
- Denser far init (VGGT conf1.5 -> 100k far pts, merged 206k) is the key: castle BACK (held-out 1679) reconstructs with clear tiered turrets/well/moats. Exp C's far group (18k pts) was the limiter.
- Best VERIFIED render: Exp D eval_12000 (Brush's own) — clean castle surface + complete back; wisps confined to thin background.
- CAVEAT: Brush on ROCm is run-to-run NON-DETERMINISTIC (Exp D-12k clean vs Exp G-12k wispy, identical config). Overtraining (>~15k) reintroduces wisps. Sweet spot ~9-12k.
- needle% metric CONFIRMED useless (rose to 95% while renders improved). Judge by renders only.
- Post-hoc clean (drop haze op<0.18 + true-needles max/mid>8 + floaters): 397k->105k. Not faithfully verifiable headless; use SuperSplat.

### VERDICT (updated per Santiago)
- COMPLETENESS: 13-view dense init WINS — recovers castle back that 6-view (Exp B) missed. This is the base going forward.
- CLEANLINESS: castle surface can be clean (Exp D-12k); residual wisps in thin far-background are the remaining limit + run-variance.
- Final deliverable: RESULT/v13_complete/ (complete PLY + cleaned PLY + before/after back renders). SuperSplat for interactive view + Phase-E polish.

### Exp H — MASKED-VGGT init + BRIDGING subset + best-of-N  === WINNER ===
- Inpainted people out of all 13 (cv2 Telea), ran VGGT dense on inpainted close(6)+far(7)+BRIDGE(1674-1680) -> 3x100k pts, no points wasted on kids.
- Aligned all 3 to ba2 13-pose frame (Umeyama resid 0.014-0.018), merged 306k dense init.
- Ran proven config (dense init, scale-loss 8e-6, growth 3e-5, masks, 15k cap, export/eval every 3k) x2 runs (r1, r2).
- BOTH runs clean+complete at 9-12k -> masked+bridge init made clean results RELIABLE (not a non-determinism lottery anymore).
- WINNER: exp_H/r2 @ 12000. Held-out renders: BACK (1679) = full tiered castle (central turret+well, moat ring, chambers, connecting wall, crisp texture), wisps only faint corner haze. FRONT (1671) clean with beach+sky. Both cleanest+most complete of all experiments.
- Progression on castle BACK: Exp C (mush/wispy) -> Exp D (clean surface, less complete) -> Exp H (clean AND complete).

## FINAL DELIVERABLE: RESULT/v13_FINAL/
- castillo_final_13view.ply (573k) + castillo_final_cleaned.ply (408k, light floater/oversize prune)
- preview_BACK/FRONT/SIDE1/SIDE2.png (Brush held-out renders, trustworthy)
- back_progression_1_expC / 2_expD / 3_FINAL.png

### PHASE: Blender import + mesh (Track A splat, Track B mesh)
- Track A: converted winning splat centers -> colored point cloud (200k, castle-cropped), rendered in Blender (EEVEE, geometry-nodes Mesh-to-Points, emission color). Castle depression/moat reads. RESULT/v13_FINAL/mesh/splat_pointcloud_*.png. (No native 3DGS Blender render without KIRI addon; point cloud is the visible proxy.)
- Track B: pymeshlab Screened Poisson from the CLEAN 306k masked+bridged dense cloud (people removed). Cropped to castle (R=1.1, 291k pts), normals(k20), Poisson depth10 samplespernode3, density-crop p15, remove-small-components, close-holes, Taubin-smooth, decimate. Vertex colors via KDTree from cloud. Export GLB/OBJ/PLY. V=357k F=714k.
- Blender headless (blender 5.1.1 --background) rendered mesh from top/front/back/side/3-4 with plane-aware orbit (PCA up-axis from mesh, Workbench + vertex color + cavity/shadows). NOTE: needed QT_QPA_PLATFORM=offscreen for pymeshlab; glTF Y-up->Z-up so compute center/up IN Blender coords.
- HONEST MESH READ: solid closed surface, castle form reads clearly from every angle (central turret/well coil, moat ring, tiered mounds, drip-sand as bumpy relief). It's an organic/lumpy Poisson surface, NOT a crisp scan — fine drip texture softened to bumps; cloud is a thin low-relief slab (thickness std 0.027 vs in-plane 0.32) so castle is genuinely shallow. Colors muted sand tones. Good VFX base mesh for sculpt/retopo.
- Deliverables: RESULT/v13_FINAL/mesh/ (castillo_mesh_final.glb/obj/ply + mesh_*.png + splat_pointcloud_*.png)

### PHASE: Blender sculpt-base scene
- Built castillo_sculpt.blend headless (Blender 5.1.1 --background) from castillo_mesh_final.glb.
- Oriented upright via PCA up-axis, centered at origin, scaled ~2u, dropped to ground, origin=geometry.
- Cleaned: remove doubles, delete loose, recalc normals outside, fill holes. Decimated base to ~142k.
- Material: Vertex Color node -> Principled Base Color (sand color visible in viewport).
- Sculpt setup: MULTIRES modifier, 1 SIMPLE level (~570k), preserves vertex colors, non-destructive. (Multires chosen over Dyntopo because Dyntopo wipes vertex colors.) 2-level multires crashed (too heavy on 285k tris) -> decimate 0.2 + 1 level = stable.
- Scene: 3-point area lights + neutral world, ground plane, camera 3/4 hero, 2 people-removed reference photos on planes. Packed external data. Saved in Sculpt mode / Sculpting workspace.
- Deliverables: RESULT/v13_FINAL/mesh/castillo_sculpt.blend, sculpt_setup_hero.png, sculpt_setup_top.png, SCULPT_HOWTO.md
- Live Blender MCP was NOT connected (localhost:9876) -> delivered as .blend file.

### LIVE BLENDER — reverted to faithful baseline (per Santiago)
- Feedback: radial-zone structuring = too circular, tower = volcano cone, drifted from photos. Uniform amplification = lava.
- REVERTED: re-imported castillo_mesh_final.glb fresh, redid ONLY honest cleanup (loose/holes/normals/gentle denoise/shade smooth/Multires). No amplification, no radial template. This clean photogrammetry mesh = faithful baseline.
- Pulled real photos (IMG_1673 front: central CONE tower w/ arch tunnel + shell on top, rampart wall, moat; IMG_1680: square keep w/ central cone in moat trench).
- Rendered baseline from 3/4 hero + top + low-front; staged next to REFERENCE_photo_front_1673.jpg / _3q_1680.jpg in RESULT/v13_FINAL/mesh/.
- HONEST READ: holds up on irregular footprint/silhouette, central tower LOCATION + secondary mound + overall layout, sand color. SOFT on: shallow relief (real cone tower doesn't rise, reads as low hollow coil not a peaked keep), arch tunnel doesn't resolve, residual cottage-cheese bumpiness + ragged edge, softened drip texture. Faithful-but-flat. Future height must come from matching specific photo features by hand, not a radial formula.
- Saved castillo_sculpt.blend (packed) at faithful baseline.
