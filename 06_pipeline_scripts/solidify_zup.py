import sys, numpy as np, trimesh
from trimesh.voxel import ops as vops
from trimesh import grouping
IN=sys.argv[1]; OUT=sys.argv[2]; PITCH=float(sys.argv[3]) if len(sys.argv)>3 else 0.0028
def log(*a): print("[SZ]",*a); sys.stdout.flush()
m=trimesh.load(IN,process=False)
vg=m.voxelized(PITCH); occ=np.asarray(vg.matrix,bool)
if occ.size>50_000_000: log("ABORT",occ.shape); sys.exit(2)
orig=(np.array(vg.transform,float)@np.array([0,0,0,1.0]))[:3]
pad=3; occ=np.pad(occ,pad,mode="constant",constant_values=False); world0=orig-pad*PITCH
import scipy.ndimage as nd
occ=nd.binary_closing(occ,iterations=1)
nx,ny,nz=occ.shape; has=occ.any(2)
top=nz-1-np.argmax(occ[:,:,::-1],axis=2)
z0=int(np.where(occ.any(axis=(0,1)))[0].min())
zidx=np.arange(nz)[None,None,:]
solid=has[...,None]&(zidx<=top[...,None])&(zidx>=z0)
log("grid",occ.shape,"solid voxels",int(solid.sum()))
mc=vops.matrix_to_marching_cubes(solid,pitch=PITCH); mc.apply_translation(world0)
comps=sorted(mc.split(only_watertight=False),key=lambda c:len(c.faces),reverse=True); mesh=comps[0]
trimesh.smoothing.filter_taubin(mesh,iterations=6)
mesh.merge_vertices(); mesh.update_faces(mesh.unique_faces()); mesh.remove_unreferenced_vertices(); mesh.fix_normals()
oe=len(grouping.group_rows(mesh.edges_sorted,require_count=1))
log("FINAL V",len(mesh.vertices),"F",len(mesh.faces),"open_edges",oe,"watertight",mesh.is_watertight,"ext",np.round(mesh.bounds[1]-mesh.bounds[0],3).tolist())
mesh.export(OUT); log("wrote",OUT)
