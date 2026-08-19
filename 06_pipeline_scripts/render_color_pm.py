import bpy, sys, os, numpy as np, mathutils
argv=sys.argv[sys.argv.index("--")+1:]
MESH, NPZ, OUTDIR = argv[0], argv[1], argv[2]; TARGETS=argv[3].split(",")
os.makedirs(OUTDIR, exist_ok=True)
def log(*a): print("[CPM]",*a); sys.stdout.flush()
z=np.load(NPZ, allow_pickle=True); poses=z["poses"]; focals=z["focals"].reshape(-1); HW=z["procHW"]; names=[str(n) for n in z["names"]]
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
bpy.ops.wm.ply_import(filepath=MESH); ob=bpy.context.selected_objects[0]
for p in ob.data.polygons: p.use_smooth=True
sc.render.engine='BLENDER_WORKBENCH'; sh=sc.display.shading
sh.light='STUDIO'; sh.color_type='VERTEX'; sh.show_cavity=True; sh.cavity_type='WORLD'; sh.cavity_ridge_factor=1.0; sh.cavity_valley_factor=1.0
sc.render.film_transparent=True
cam=bpy.data.cameras.new("c"); co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co
FLIP=mathutils.Matrix.Diagonal((1,-1,-1,1))
for t in TARGETS:
    cand=[n for n in names if n.startswith(t)]
    if not cand: log("MISS",t); continue
    i=names.index(cand[0]); H,W=int(HW[i][0]),int(HW[i][1])
    M=mathutils.Matrix([list(poses[i][r]) for r in range(4)]); co.matrix_world=M@FLIP
    cam.sensor_fit='HORIZONTAL'; cam.sensor_width=W; cam.lens=float(focals[i])
    sc.render.resolution_x=W*2; sc.render.resolution_y=H*2
    sc.render.filepath=os.path.join(OUTDIR,f"col_{t}.png"); bpy.ops.render.render(write_still=True); log("wrote",t)
log("DONE")
