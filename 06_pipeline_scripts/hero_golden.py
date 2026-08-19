import bpy, sys, os, math, mathutils, bmesh, numpy as np
A=sys.argv[sys.argv.index("--")+1:]
GLB,TEX,OUT,AZ,ELEV=A[0],A[1],A[2],float(A[3]),float(A[4])
def log(*a): print("[GOLD]",*a); sys.stdout.flush()
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=GLB)
ob=[o for o in sc.objects if o.type=='MESH'][0]; bpy.context.view_layer.objects.active=ob
me=ob.data
co=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)
cx,cy=np.median(co[:,0]),np.median(co[:,1]); r=np.hypot(co[:,0]-cx,co[:,1]-cy); Rt=np.percentile(r,98)*0.9
bm=bmesh.new(); bm.from_mesh(me)
delf=[f for f in bm.faces if any(math.hypot(v.co.x-cx,v.co.y-cy)>Rt for v in f.verts)]
bmesh.ops.delete(bm,geom=delf,context='FACES')
loose=[v for v in bm.verts if not v.link_faces]; bmesh.ops.delete(bm,geom=loose,context='VERTS')
bm.to_mesh(me); bm.free()
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
sm=ob.modifiers.new("sm","SMOOTH"); sm.iterations=4; sm.factor=0.5; bpy.ops.object.modifier_apply(modifier=sm.name)
for p in me.polygons: p.use_smooth=True
bb=[ob.matrix_world@mathutils.Vector(c) for c in ob.bound_box]
mn=mathutils.Vector((min(v.x for v in bb),min(v.y for v in bb),min(v.z for v in bb)))
mx=mathutils.Vector((max(v.x for v in bb),max(v.y for v in bb),max(v.z for v in bb)))
ctr=(mn+mx)/2; ob.location=(-ctr.x,-ctr.y,-mn.z); bpy.context.view_layer.update()
size=max((mx-mn).x,(mx-mn).y); H=(mx-mn).z
def setin(b,n,v):
    if n in b.inputs: b.inputs[n].default_value=v
mat=bpy.data.materials.new("sand"); mat.use_nodes=True; nt=mat.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
out=nt.nodes.new("ShaderNodeOutputMaterial"); bsdf=nt.nodes.new("ShaderNodeBsdfPrincipled"); nt.links.new(bsdf.outputs[0],out.inputs["Surface"])
img=bpy.data.images.load(TEX); tex=nt.nodes.new("ShaderNodeTexImage"); tex.image=img
uv=nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(uv.outputs["UV"],tex.inputs["Vector"])
warm=nt.nodes.new("ShaderNodeMixRGB"); warm.blend_type='MULTIPLY'; warm.inputs["Fac"].default_value=0.6; warm.inputs["Color2"].default_value=(1.35,1.02,0.66,1)
nt.links.new(tex.outputs["Color"],warm.inputs["Color1"])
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
bpy.ops.mesh.primitive_plane_add(size=size*10, location=(0,0,-0.002))
gp=bpy.context.active_object; gm=bpy.data.materials.new("g"); gm.use_nodes=True
gb=gm.node_tree.nodes["Principled BSDF"]; gb.inputs["Base Color"].default_value=(0.78,0.60,0.40,1); gb.inputs["Roughness"].default_value=1.0
gp.data.materials.append(gm)
# world sky (subtle blue ambient, low strength)
if sc.world is None: sc.world=bpy.data.worlds.new("w")
sc.world.use_nodes=True; wn=sc.world.node_tree
for n in list(wn.nodes): wn.nodes.remove(n)
wout=wn.nodes.new("ShaderNodeOutputWorld"); bg=wn.nodes.new("ShaderNodeBackground")
grad=wn.nodes.new("ShaderNodeValToRGB"); grad.color_ramp.elements[0].color=(0.9,0.55,0.28,1); grad.color_ramp.elements[1].color=(0.32,0.45,0.7,1)
tc=wn.nodes.new("ShaderNodeTexCoord"); sep=wn.nodes.new("ShaderNodeSeparateXYZ"); nt2=wn
wn.links.new(tc.outputs["Generated"],sep.inputs["Vector"]); wn.links.new(sep.outputs["Z"],grad.inputs["Fac"])
wn.links.new(grad.outputs["Color"],bg.inputs["Color"]); bg.inputs["Strength"].default_value=0.5; wn.links.new(bg.outputs[0],wout.inputs["Surface"])
# lights
sun=bpy.data.lights.new("key","SUN"); so=bpy.data.objects.new("key",sun); sc.collection.objects.link(so)
sun.energy=3.4; sun.color=(1.0,0.58,0.30); sun.angle=math.radians(2.5)
kaz=math.radians(AZ+120); so.rotation_euler=(math.radians(90-12),0,kaz)
fil=bpy.data.lights.new("fill","SUN"); fo=bpy.data.objects.new("fill",fil); sc.collection.objects.link(fo)
fil.energy=0.45; fil.color=(0.45,0.58,0.85); fil.angle=math.radians(10); fo.rotation_euler=(math.radians(90-50),0,kaz+math.radians(150))
rim=bpy.data.lights.new("rim","SUN"); ro=bpy.data.objects.new("rim",rim); sc.collection.objects.link(ro)
rim.energy=1.6; rim.color=(1.0,0.62,0.32); rim.angle=math.radians(3); ro.rotation_euler=(math.radians(90-6),0,kaz+math.radians(15))
cam=bpy.data.cameras.new("c"); cO=bpy.data.objects.new("c",cam); sc.collection.objects.link(cO); sc.camera=cO; cam.lens=62
E=math.radians(ELEV); ang=math.radians(AZ); R=size*2.35; look=mathutils.Vector((0,0,H*0.42))
cO.location=(R*math.cos(ang)*math.cos(E), R*math.sin(ang)*math.cos(E), H*0.42+R*math.sin(E))
d=(look-mathutils.Vector(cO.location)).normalized(); cO.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
cam.dof.use_dof=True; cam.dof.focus_distance=(look-mathutils.Vector(cO.location)).length; cam.dof.aperture_fstop=3.2
sc.render.engine='CYCLES'; pr=bpy.context.preferences.addons['cycles'].preferences; pr.compute_device_type='HIP'; pr.refresh_devices()
for dv in pr.devices: dv.use=(dv.type=='HIP')
sc.cycles.device='GPU'; sc.cycles.samples=200; sc.cycles.use_denoising=True
try: sc.cycles.denoiser='OPENIMAGEDENOISE'
except Exception: pass
sc.render.resolution_x=1920; sc.render.resolution_y=1080
sc.view_settings.view_transform='Filmic'
try: sc.view_settings.look='Medium Contrast'
except Exception: pass
sc.view_settings.exposure=-0.7
sc.render.filepath=OUT
log("render golden hour v2","az",AZ,"camElev",ELEV)
bpy.ops.render.render(write_still=True); log("wrote",OUT)
