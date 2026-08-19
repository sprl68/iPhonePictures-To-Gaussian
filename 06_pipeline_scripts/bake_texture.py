import bpy, sys, os, numpy as np, mathutils
A=sys.argv[sys.argv.index("--")+1:]
MESH,NPZ,OUTDIR,TARGETS,DECIM,TEXRES=A[0],A[1],A[2],A[3].split(","),float(A[4]),int(A[5])
os.makedirs(OUTDIR,exist_ok=True)
def log(*a): print("[BAKE]",*a); sys.stdout.flush()
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
bpy.ops.wm.ply_import(filepath=MESH); ob=bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active=ob
log("imported F",len(ob.data.polygons),"color_attrs",[c.name for c in ob.data.color_attributes])
# decimate
if DECIM<1.0:
    d=ob.modifiers.new("dec","DECIMATE"); d.ratio=DECIM; bpy.ops.object.modifier_apply(modifier=d.name)
    log("after decimate F",len(ob.data.polygons))
for p in ob.data.polygons: p.use_smooth=True
# smart UV
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
bpy.ops.object.mode_set(mode='OBJECT')
cattr=ob.data.color_attributes[0].name
img=bpy.data.images.new("castle_tex",TEXRES,TEXRES)
# material: emission from vertex color, + image node as bake target
mat=bpy.data.materials.new("bakemat"); mat.use_nodes=True; nt=mat.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
out=nt.nodes.new("ShaderNodeOutputMaterial"); emit=nt.nodes.new("ShaderNodeEmission")
attr=nt.nodes.new("ShaderNodeVertexColor"); attr.layer_name=cattr
nt.links.new(attr.outputs["Color"],emit.inputs["Color"]); nt.links.new(emit.outputs[0],out.inputs["Surface"])
texnode=nt.nodes.new("ShaderNodeTexImage"); texnode.image=img; texnode.select=True; nt.nodes.active=texnode
ob.data.materials.clear(); ob.data.materials.append(mat)
sc.render.engine='CYCLES'; sc.cycles.device='CPU'; sc.cycles.samples=2
sc.render.bake.use_pass_direct=False; sc.render.bake.use_pass_indirect=False; sc.render.bake.margin=8
log("baking...")
bpy.ops.object.bake(type='EMIT')
tp=os.path.join(OUTDIR,"castle_texture.png"); img.filepath_raw=tp; img.file_format='PNG'; img.save(); log("texture",tp)
# swap to principled+texture for export/render
mat2=bpy.data.materials.new("texmat"); mat2.use_nodes=True; nt2=mat2.node_tree
bsdf=nt2.nodes["Principled BSDF"]; ti=nt2.nodes.new("ShaderNodeTexImage"); ti.image=img
nt2.links.new(ti.outputs["Color"],bsdf.inputs["Base Color"]); bsdf.inputs["Roughness"].default_value=0.95
ob.data.materials.clear(); ob.data.materials.append(mat2)
# export glb/obj with texture
bpy.ops.export_scene.gltf(filepath=os.path.join(OUTDIR,"castle_textured.glb"), use_selection=True)
bpy.ops.wm.obj_export(filepath=os.path.join(OUTDIR,"castle_textured.obj"), export_materials=True)
log("exported glb/obj")
# render frontal/elevated (EEVEE) via mast3r2 poses
sc.render.engine='BLENDER_EEVEE_NEXT'
sc.render.film_transparent=True
z=np.load(NPZ,allow_pickle=True); poses=z["poses"]; focals=z["focals"].reshape(-1); HW=z["procHW"]; names=[str(n) for n in z["names"]]
cam=bpy.data.cameras.new("c"); co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co
# simple sun
lt=bpy.data.lights.new("s","SUN"); lo=bpy.data.objects.new("s",lt); sc.collection.objects.link(lo); lt.energy=3.0; lo.rotation_euler=(0.6,0.2,0.3)
sc.world=bpy.data.worlds.new("w"); sc.world.use_nodes=True; sc.world.node_tree.nodes["Background"].inputs[1].default_value=1.0
FLIP=mathutils.Matrix.Diagonal((1,-1,-1,1))
for t in TARGETS:
    cand=[n for n in names if n.startswith(t)]
    if not cand: continue
    i=names.index(cand[0]); H,W=int(HW[i][0]),int(HW[i][1])
    co.matrix_world=mathutils.Matrix([list(poses[i][r]) for r in range(4)])@FLIP
    cam.sensor_fit='HORIZONTAL'; cam.sensor_width=W; cam.lens=float(focals[i])
    sc.render.resolution_x=W*2; sc.render.resolution_y=H*2
    sc.render.filepath=os.path.join(OUTDIR,f"tex_{t}.png"); bpy.ops.render.render(write_still=True); log("render",t)
log("DONE")
