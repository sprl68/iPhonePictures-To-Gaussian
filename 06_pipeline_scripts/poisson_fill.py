import sys, numpy as np, open3d as o3d
IN="/SharedStorage/AI/castillo_deepdive/deepdive/recon/mesh_dense/splat_cloud.ply"
NPZ="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out/mast3r2_cameras.npz"
OUT=sys.argv[1]; DEPTH=int(sys.argv[2]) if len(sys.argv)>2 else 10; QCROP=float(sys.argv[3]) if len(sys.argv)>3 else 0.02; HOLE=float(sys.argv[4]) if len(sys.argv)>4 else 0.1
def log(*a): print("[FILL]",*a); sys.stdout.flush()
def open_edges(mesh):
    m=o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    return int(m.get_non_manifold_edges().shape[0]) if False else None
pcd=o3d.io.read_point_cloud(IN); pcd,_=pcd.remove_statistical_outlier(20,2.0)
P=np.asarray(pcd.points); col=np.asarray(pcd.colors)
z=np.load(NPZ,allow_pickle=True); Ccam=z['poses'][:,:3,3]
pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
pcd.orient_normals_towards_camera_location(camera_location=Ccam.mean(0))
mesh,dens=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=DEPTH, scale=1.05, linear_fit=False)
dens=np.asarray(dens); mesh.remove_vertices_by_mask(dens<np.quantile(dens,QCROP))
center=np.load(IN+".center.npy"); V=np.asarray(mesh.vertices); r=np.linalg.norm(V-center,axis=1)
Rc=np.percentile(np.linalg.norm(P-center,axis=1),98); mesh.remove_vertices_by_mask(r>Rc)
mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
tl,cnt,_=mesh.cluster_connected_triangles(); tl=np.asarray(tl); cnt=np.asarray(cnt)
mesh.remove_triangles_by_mask(tl!=int(np.argmax(cnt))); mesh.remove_unreferenced_vertices()
# boundary edges before fill
mt=o3d.t.geometry.TriangleMesh.from_legacy(mesh)
be0=int(mt.get_boundary_edges().shape[0]) if hasattr(mt,'get_boundary_edges') else -1
log("F before fill",len(np.asarray(mesh.triangles)),"boundary_edges",be0)
# fill holes up to HOLE size
mt=mt.fill_holes(hole_size=HOLE)
mesh2=mt.to_legacy()
import numpy as _np
V2=_np.asarray(mesh2.vertices); bad=_np.linalg.norm(V2-center,axis=1)>Rc*1.5
mesh2.remove_vertices_by_mask(bad); mesh2.remove_degenerate_triangles(); mesh2.remove_unreferenced_vertices()
_tl,_cnt,_=mesh2.cluster_connected_triangles(); _tl=_np.asarray(_tl);_cnt=_np.asarray(_cnt)
mesh2.remove_triangles_by_mask(_tl!=int(_np.argmax(_cnt))); mesh2.remove_unreferenced_vertices()
be1=-1
try:
    be1=int(o3d.t.geometry.TriangleMesh.from_legacy(mesh2).get_boundary_edges().shape[0])
except Exception: pass
log("F after fill",len(np.asarray(mesh2.triangles)),"boundary_edges",be1)
# color transfer
from scipy.spatial import cKDTree
tree=cKDTree(P); V=np.asarray(mesh2.vertices); _,idx=tree.query(V,k=1)
mesh2.vertex_colors=o3d.utility.Vector3dVector(col[idx]); mesh2.compute_vertex_normals()
ext=V.max(0)-V.min(0); log("FINAL V",len(V),"F",len(np.asarray(mesh2.triangles)),"ext",np.round(ext,3).tolist())
o3d.io.write_triangle_mesh(OUT, mesh2)
log("wrote",OUT,"DONE")
