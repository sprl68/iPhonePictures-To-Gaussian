import bpy, sys, os, math, mathutils, bmesh, numpy as np
A=sys.argv[sys.argv.index("--")+1:]
GLB,TEX,OUTDIR,NFR=A[0],A[1],A[2],int(A[3]); TEST=(len(A)>4 and A[4]=="test")
os.makedirs(OUTDIR,exist_ok=True)
def log(*a): print("[TTF]",*a); sys.stdout.flush()
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=GLB)
ob=[o for o in sc.objects if o.type=='MESH'][0]; bpy.context.view_layer.objects.active=ob
me=ob.data
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
# ---- smooth ONLY the side/base (vertices whose normal is near-horizontal) ----
bm=bmesh.new(); bm.from_mesh(me); bm.normal_update()
vc=np.array([[v.co.x,v.co.y,v.co.z] for v in bm.verts])
cx,cy=np.median(vc[:,0]),np.median(vc[:,1]); rr=np.hypot(vc[:,0]-cx,vc[:,1]-cy); rmax=np.percentile(rr,99.5)
# perimeter wall ring (outer) OR near-horizontal-facing low verts -> smooth; interior castle untouched
side=[v for k,v in enumerate(bm.verts) if rr[k]>0.80*rmax or (abs(v.normal.z)<0.45 and vc[k,2]<vc[:,2].min()+0.6*(vc[:,2].max()-vc[:,2].min()))]
log("wall verts to smooth",len(side),"of",len(bm.verts))
for _ in range(28):
    bmesh.ops.smooth_vert(bm, verts=side, factor=0.6, use_axis_x=True, use_axis_y=True, use_axis_z=True)
bm.to_mesh(me); bm.free()
for p in me.polygons: p.use_smooth=True
bb=[ob.matrix_world@mathutils.Vector(c) for c in ob.bound_box]
mn=mathutils.Vector((min(v.x for v in bb),min(v.y for v in bb),min(v.z for v in bb)))
mx=mathutils.Vector((max(v.x for v in bb),max(v.y for v in bb),max(v.z for v in bb)))
ctr=(mn+mx)/2; ob.location=(-ctr.x,-ctr.y,-mn.z); bpy.context.view_layer.update()
size=max((mx-mn).x,(mx-mn).y); H=(mx-mn).z
def setin(b,n,v):
    if n in b.inputs: b.inputs[n].default_value=v
# ---- approved golden PBR sand material ----
mat=bpy.data.materials.new("sand"); mat.use_nodes=True; nt=mat.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
out=nt.nodes.new("ShaderNodeOutputMaterial"); bsdf=nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(bsdf.outputs[0],out.inputs["Surface"])
img=bpy.data.images.load(TEX); tx=nt.nodes.new("ShaderNodeTexImage"); tx.image=img
uv=nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(uv.outputs["UV"],tx.inputs["Vector"])
warm=nt.nodes.new("ShaderNodeMixRGB"); warm.blend_type='MULTIPLY'; warm.inputs["Fac"].default_value=0.6; warm.inputs["Color2"].default_value=(1.35,1.02,0.66,1)
nt.links.new(tx.outputs["Color"],warm.inputs["Color1"])
hs=nt.nodes.new("ShaderNodeHueSaturation"); hs.inputs["Saturation"].default_value=1.3
nt.links.new(warm.outputs["Color"],hs.inputs["Color"]); nt.links.new(hs.outputs["Color"],bsdf.inputs["Base Color"])
setin(bsdf,"Metallic",0.0); setin(bsdf,"Roughness",0.95); setin(bsdf,"Specular IOR Level",0.2); setin(bsdf,"Subsurface Weight",0.05)
if "Subsurface Radius" in bsdf.inputs: bsdf.inputs["Subsurface Radius"].default_value=(0.03,0.016,0.008)
setin(bsdf,"Subsurface Scale",0.03)
nco=nt.nodes.new("ShaderNodeTexNoise"); nco.inputs["Scale"].default_value=18; nco.inputs["Detail"].default_value=3
bco=nt.nodes.new("ShaderNodeBump"); bco.inputs["Strength"].default_value=0.05; bco.inputs["Distance"].default_value=0.003; nt.links.new(nco.outputs["Fac"],bco.inputs["Height"])
nfi=nt.nodes.new("ShaderNodeTexNoise"); nfi.inputs["Scale"].default_value=320; nfi.inputs["Detail"].default_value=2
bfi=nt.nodes.new("ShaderNodeBump"); bfi.inputs["Strength"].default_value=0.07; bfi.inputs["Distance"].default_value=0.0015
nt.links.new(nfi.outputs["Fac"],bfi.inputs["Height"]); nt.links.new(bco.outputs["Normal"],bfi.inputs["Normal"]); nt.links.new(bfi.outputs["Normal"],bsdf.inputs["Normal"])
me.materials.clear(); me.materials.append(mat)
# wall material: plain compacted golden sand (avoids top-down UV stretch streaks on vertical wall)
wm=bpy.data.materials.new("wall"); wm.use_nodes=True; wnt=wm.node_tree; wb=wnt.nodes["Principled BSDF"]
wb.inputs["Roughness"].default_value=1.0; setin(wb,"Metallic",0.0)
wtc=wnt.nodes.new("ShaderNodeTexCoord")
wcn=wnt.nodes.new("ShaderNodeTexNoise"); wcn.inputs["Scale"].default_value=8; wcn.inputs["Detail"].default_value=3
wnt.links.new(wtc.outputs["Object"],wcn.inputs["Vector"])
wcr=wnt.nodes.new("ShaderNodeValToRGB"); wcr.color_ramp.elements[0].color=(0.72,0.54,0.34,1); wcr.color_ramp.elements[1].color=(0.55,0.39,0.24,1)
wnt.links.new(wcn.outputs["Fac"],wcr.inputs["Fac"]); wnt.links.new(wcr.outputs["Color"],wb.inputs["Base Color"])
wnn=wnt.nodes.new("ShaderNodeTexNoise"); wnn.inputs["Scale"].default_value=60; wnn.inputs["Detail"].default_value=3
wnt.links.new(wtc.outputs["Object"],wnn.inputs["Vector"])
wnb=wnt.nodes.new("ShaderNodeBump"); wnb.inputs["Strength"].default_value=0.18; wnt.links.new(wnn.outputs["Fac"],wnb.inputs["Height"]); wnt.links.new(wnb.outputs["Normal"],wb.inputs["Normal"])
me.materials.append(wm)
_vc=np.array([[v.co.x,v.co.y] for v in me.vertices]); _cx,_cy=np.median(_vc[:,0]),np.median(_vc[:,1])
_rmax=np.percentile(np.hypot(_vc[:,0]-_cx,_vc[:,1]-_cy),99.5)
for poly in me.polygons:
    pc=poly.center; rad=((pc.x-_cx)**2+(pc.y-_cy)**2)**0.5
    if rad>0.70*_rmax and abs(poly.normal.z)<0.5: poly.material_index=1
# ground
bpy.ops.mesh.primitive_plane_add(size=size*12, location=(0,0,-0.002))
gp=bpy.context.active_object; gm=bpy.data.materials.new("g"); gm.use_nodes=True
gb=gm.node_tree.nodes["Principled BSDF"]; gb.inputs["Base Color"].default_value=(0.78,0.60,0.40,1); gb.inputs["Roughness"].default_value=1.0
gp.data.materials.append(gm)
# world gradient sky (orange->blue), fixed to world
if sc.world is None: sc.world=bpy.data.worlds.new("w")
sc.world.use_nodes=True; wn=sc.world.node_tree
for n in list(wn.nodes): wn.nodes.remove(n)
wout=wn.nodes.new("ShaderNodeOutputWorld"); bg=wn.nodes.new("ShaderNodeBackground")
grad=wn.nodes.new("ShaderNodeValToRGB"); grad.color_ramp.elements[0].color=(0.9,0.55,0.28,1); grad.color_ramp.elements[1].color=(0.32,0.45,0.7,1)
tc=wn.nodes.new("ShaderNodeTexCoord"); sep=wn.nodes.new("ShaderNodeSeparateXYZ")
wn.links.new(tc.outputs["Generated"],sep.inputs["Vector"]); wn.links.new(sep.outputs["Z"],grad.inputs["Fac"])
wn.links.new(grad.outputs["Color"],bg.inputs["Color"]); bg.inputs["Strength"].default_value=0.5; wn.links.new(bg.outputs[0],wout.inputs["Surface"])
# lights fixed to world (shadows rotate as camera orbits)
KAZ=math.radians(100)
sun=bpy.data.lights.new("key","SUN"); so=bpy.data.objects.new("key",sun); sc.collection.objects.link(so)
sun.energy=3.4; sun.color=(1.0,0.58,0.30); sun.angle=math.radians(2.5); so.rotation_euler=(math.radians(90-12),0,KAZ)
fil=bpy.data.lights.new("fill","SUN"); fo=bpy.data.objects.new("fill",fil); sc.collection.objects.link(fo)
fil.energy=0.45; fil.color=(0.45,0.58,0.85); fil.angle=math.radians(10); fo.rotation_euler=(math.radians(90-50),0,KAZ+math.radians(150))
rim=bpy.data.lights.new("rim","SUN"); ro=bpy.data.objects.new("rim",rim); sc.collection.objects.link(ro)
rim.energy=1.6; rim.color=(1.0,0.62,0.32); rim.angle=math.radians(3); ro.rotation_euler=(math.radians(90-6),0,KAZ+math.radians(15))
# camera orbit
cam=bpy.data.cameras.new("c"); cO=bpy.data.objects.new("c",cam); sc.collection.objects.link(cO); sc.camera=cO; cam.lens=62
cam.dof.use_dof=True; cam.dof.aperture_fstop=4.0
E=math.radians(45); R=size*2.35; look=mathutils.Vector((0,0,H*0.42))
sc.render.engine='CYCLES'; pr=bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type='HIP'; pr.refresh_devices()
for dv in pr.devices: dv.use=(dv.type=='HIP')
sc.cycles.device='GPU'; sc.cycles.samples=96; sc.cycles.use_denoising=True
try: sc.cycles.denoiser='OPENIMAGEDENOISE'
except Exception: pass
sc.render.resolution_x=1920; sc.render.resolution_y=1080
sc.view_settings.view_transform='Filmic'
try: sc.view_settings.look='Medium Contrast'
except Exception: pass
sc.view_settings.exposure=-0.7
frames=[0,NFR//3,2*NFR//3] if TEST else range(NFR)
for i in frames:
    ang=2*math.pi*i/NFR
    cO.location=(R*math.cos(ang)*math.cos(E), R*math.sin(ang)*math.cos(E), H*0.42+R*math.sin(E))
    d=(look-mathutils.Vector(cO.location)).normalized(); cO.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
    cam.dof.focus_distance=(look-mathutils.Vector(cO.location)).length
    tag=f"t_{i:04d}" if TEST else f"f_{i:04d}"
    sc.render.filepath=os.path.join(OUTDIR,tag+".png"); bpy.ops.render.render(write_still=True)
    if TEST or i%24==0: log("frame",i)
log("DONE")
