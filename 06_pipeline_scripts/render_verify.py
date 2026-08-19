import bpy, sys, os, numpy as np, mathutils
A=sys.argv[sys.argv.index("--")+1:]
GLB,NPZ,T4P,OUTDIR,TARGET=A[0],A[1],A[2],A[3],A[4]
os.makedirs(OUTDIR,exist_ok=True)
def log(*a): print("[VER]",*a); sys.stdout.flush()
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=GLB); ob=[o for o in sc.objects if o.type=='MESH'][0]; bpy.context.view_layer.objects.active=ob
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
for p in ob.data.polygons: p.use_smooth=True
sc.render.engine='BLENDER_WORKBENCH'; sh=sc.display.shading
sh.light='STUDIO'; sh.color_type='TEXTURE'; sh.show_cavity=True; sh.cavity_type='WORLD'; sh.cavity_ridge_factor=0.7; sh.cavity_valley_factor=0.7; sh.show_shadows=True
sc.view_settings.exposure=1.0; sc.render.film_transparent=False
sc.world=bpy.data.worlds.new("w"); sc.world.use_nodes=True; sc.world.node_tree.nodes["Background"].inputs[0].default_value=(0.5,0.55,0.62,1)
T4=np.load(T4P); T4m=mathutils.Matrix([list(T4[r]) for r in range(4)])
z=np.load(NPZ,allow_pickle=True); poses=z["poses"]; focals=z["focals"].reshape(-1); HW=z["procHW"]; names=[str(n) for n in z["names"]]
cam=bpy.data.cameras.new("c"); co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co
F=mathutils.Matrix.Diagonal((1,-1,-1,1))
cand=[n for n in names if n.startswith(TARGET)][0]; i=names.index(cand); H,W=int(HW[i][0]),int(HW[i][1])
co.matrix_world=(T4m@mathutils.Matrix([list(poses[i][r]) for r in range(4)]))@F
cam.sensor_fit='HORIZONTAL'; cam.sensor_width=W; cam.lens=float(focals[i])
sc.render.resolution_x=W*2; sc.render.resolution_y=H*2
sc.render.filepath=os.path.join(OUTDIR,f"verify_{TARGET}.png"); bpy.ops.render.render(write_still=True); log("wrote",TARGET)
