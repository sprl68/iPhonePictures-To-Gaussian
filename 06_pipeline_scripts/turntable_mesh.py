import bpy, sys, os, math, mathutils
A=sys.argv[sys.argv.index("--")+1:]
GLB,OUTDIR,NFR=A[0],A[1],int(A[2])
os.makedirs(OUTDIR,exist_ok=True)
def log(*a): print("[TT]",*a); sys.stdout.flush()
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=GLB)
ob=[o for o in sc.objects if o.type=='MESH'][0]; bpy.context.view_layer.objects.active=ob
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.mesh.normals_make_consistent(inside=False); bpy.ops.object.mode_set(mode='OBJECT')
for p in ob.data.polygons: p.use_smooth=True
# center at origin
bb=[ob.matrix_world@mathutils.Vector(c) for c in ob.bound_box]
mn=mathutils.Vector((min(v.x for v in bb),min(v.y for v in bb),min(v.z for v in bb)))
mx=mathutils.Vector((max(v.x for v in bb),max(v.y for v in bb),max(v.z for v in bb)))
ctr=(mn+mx)/2; ob.location=(-ctr.x,-ctr.y,-mn.z); bpy.context.view_layer.update()
size=max((mx-mn).x,(mx-mn).y); H=(mx-mn).z; look=mathutils.Vector((0,0,H*0.4))
sc.render.engine='BLENDER_WORKBENCH'; sh=sc.display.shading
sh.light='STUDIO'; sh.color_type='TEXTURE'; sh.show_cavity=True; sh.cavity_type='WORLD'; sh.cavity_ridge_factor=0.6; sh.cavity_valley_factor=0.6; sh.show_shadows=True; sh.shadow_intensity=0.25
sc.view_settings.exposure=1.1
sc.render.film_transparent=False
sc.world=bpy.data.worlds.new("w"); sc.world.use_nodes=True; sc.world.node_tree.nodes["Background"].inputs[0].default_value=(0.62,0.68,0.78,1)
sc.render.resolution_x=1920; sc.render.resolution_y=1080; sc.render.image_settings.file_format='PNG'
cam=bpy.data.cameras.new("c"); co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co; cam.lens=55
R=size*2.0; elev=math.radians(40)
for i in range(NFR):
    ang=2*math.pi*i/NFR
    co.location=(R*math.cos(ang)*math.cos(elev), R*math.sin(ang)*math.cos(elev), H*0.4+R*math.sin(elev))
    d=(look-mathutils.Vector(co.location)).normalized(); co.rotation_euler=d.to_track_quat('-Z','Y').to_euler()
    sc.render.filepath=os.path.join(OUTDIR,f"f_{i:04d}.png"); bpy.ops.render.render(write_still=True)
    if i%24==0: log("frame",i)
log("DONE",NFR)
