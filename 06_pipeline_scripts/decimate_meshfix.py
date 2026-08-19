import open3d as o3d, numpy as np, trimesh, pymeshfix, sys
from trimesh import grouping
IN=sys.argv[1]; OUT=sys.argv[2]; TARGET=int(sys.argv[3]) if len(sys.argv)>3 else 350000
def log(*a): print("[FIX]",*a); sys.stdout.flush()
m=o3d.io.read_triangle_mesh(IN); log("in F",len(m.triangles))
m=m.simplify_quadric_decimation(TARGET); m.remove_degenerate_triangles(); m.remove_unreferenced_vertices()
log("decimated F",len(m.triangles))
v=np.asarray(m.vertices); f=np.asarray(m.triangles)
tm=trimesh.Trimesh(v,f,process=False); log("pre-fix open_edges",len(grouping.group_rows(tm.edges_sorted,require_count=1)))
mf=pymeshfix.MeshFix(v,f); mf.repair()
out=trimesh.Trimesh(mf.v,mf.f,process=False)
oe=len(grouping.group_rows(out.edges_sorted,require_count=1))
log("FIXED V",len(mf.v),"F",len(mf.f),"open_edges",oe,"watertight",out.is_watertight,"ext",np.round(out.bounds[1]-out.bounds[0],3).tolist())
out.export(OUT); log("wrote",OUT)
