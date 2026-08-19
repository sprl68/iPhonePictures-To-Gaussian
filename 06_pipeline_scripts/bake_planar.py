import bpy, sys, os, numpy as np, mathutils
A=sys.argv[sys.argv.index("--")+1:]
MESH,NPZ,OUTDIR,TARGETS,DECIM,TEXRES=A[0],A[1],A[2],A[3].split(","),float(A[4]),int(A[5])
os.makedirs(OUTDIR,exist_ok=True)
def log(*a): print("[BAKE2]",*a); sys.stdout.flush()
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
bpy.ops.wm.ply_import(filepath=MESH); ob=bpy.context.selected_objects[0]; bpy.context.view_layer.objects.active=ob
if DECIM<1.0:
    d=ob.modifiers.new("dec","DECIMATE"); d.ratio=DECIM; bpy.ops.object.modifier_apply(modifier=d.name)
me=ob.data; log("F",len(me.polygons),"color_attrs",[c.name for c in me.color_attributes])
for p in me.polygons: p.use_smooth=True
# planar top-down UV (vectorized): uv = normalized (x,y)
co=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
minx,miny=co[:,0].min(),co[:,1].min(); sx=co[:,0].max()-minx; sy=co[:,1].max()-miny; s=max(sx,sy)
li=np.empty(len(me.loops),dtype=np.int64); me.loops.foreach_get('vertex_index',li)
uv=np.empty((len(me.loops),2)); uv[:,0]=(co[li,0]-minx)/s; uv[:,1]=(co[li,1]-miny)/s
uvl=me.uv_layers.new(name="UVMap"); uvl.data.foreach_set('uv', uv.reshape(-1))
cattr=me.color_attributes[0].name
img=bpy.data.images.new("castle_tex",TEXRES,TEXRES)
mat=bpy.data.materials.new("bm"); mat.use_nodes=True; nt=mat.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
out=nt.nodes.new("ShaderNodeOutputMaterial"); emit=nt.nodes.new("ShaderNodeEmission")
vc=nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name=cattr
nt.links.new(vc.outputs["Color"],emit.inputs["Color"]); nt.links.new(emit.outputs[0],out.inputs["Surface"])
tn=nt.nodes.new("ShaderNodeTexImage"); tn.image=img; tn.select=True; nt.nodes.active=tn
me.materials.clear(); me.materials.append(mat)
sc.render.engine='CYCLES'; sc.cycles.device='CPU'; sc.cycles.samples=2
sc.render.bake.use_pass_direct=False; sc.render.bake.use_pass_indirect=False; sc.render.bake.margin=6
log("baking planar UV..."); bpy.ops.object.bake(type='EMIT')
tp=os.path.join(OUTDIR,"castle_texture.png"); img.filepath_raw=tp; img.file_format='PNG'; img.save(); log("tex",tp)
# principled+texture
mat2=bpy.data.materials.new("tm"); mat2.use_nodes=True; nt2=mat2.node_tree; b=nt2.nodes["Principled BSDF"]
ti=nt2.nodes.new("ShaderNodeTexImage"); ti.image=img; nt2.links.new(ti.outputs["Color"],b.inputs["Base Color"]); b.inputs["Roughness"].default_value=0.95
me.materials.clear(); me.materials.append(mat2)
bpy.ops.export_scene.gltf(filepath=os.path.join(OUTDIR,"castle_textured.glb"), use_selection=True)
bpy.ops.wm.obj_export(filepath=os.path.join(OUTDIR,"castle_textured.obj"), export_materials=True)
log("exported")
# render frontal/elevated
sc.render.engine='BLENDER_EEVEE'; sc.render.film_transparent=True
lt=bpy.data.lights.new("s","SUN"); lo=bpy.data.objects.new("s",lt); sc.collection.objects.link(lo); lt.energy=4.0; lo.rotation_euler=(0.5,0.1,0.4)
sc.world=bpy.data.worlds.new("w"); sc.world.use_nodes=True; sc.world.node_tree.nodes["Background"].inputs[1].default_value=1.2
z=np.load(NPZ,allow_pickle=True); poses=z["poses"]; focals=z["focals"].reshape(-1); HW=z["procHW"]; names=[str(n) for n in z["names"]]
cam=bpy.data.cameras.new("c"); co2=bpy.data.objects.new("c",cam); sc.collection.objects.link(co2); sc.camera=co2
F=mathutils.Matrix.Diagonal((1,-1,-1,1))
for t in TARGETS:
    cand=[n for n in names if n.startswith(t)]
    if not cand: continue
    i=names.index(cand[0]); H,W=int(HW[i][0]),int(HW[i][1])
    co2.matrix_world=mathutils.Matrix([list(poses[i][r]) for r in range(4)])@F
    cam.sensor_fit='HORIZONTAL'; cam.sensor_width=W; cam.lens=float(focals[i])
    sc.render.resolution_x=W*2; sc.render.resolution_y=H*2
    sc.render.filepath=os.path.join(OUTDIR,f"tex_{t}.png"); bpy.ops.render.render(write_still=True); log("render",t)
log("DONE")
