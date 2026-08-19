import sys, numpy as np, open3d as o3d
IN="/SharedStorage/AI/castillo_deepdive/deepdive/recon/mesh_dense/splat_cloud.ply"
NPZ="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out/mast3r2_cameras.npz"
OUT=sys.argv[1]; DEPTH=int(sys.argv[2]) if len(sys.argv)>2 else 10; QCROP=float(sys.argv[3]) if len(sys.argv)>3 else 0.05
def log(*a): print("[PFS]",*a); sys.stdout.flush()
pcd=o3d.io.read_point_cloud(IN); P=np.asarray(pcd.points); col=np.asarray(pcd.colors)
log("cloud",len(P))
pcd,ind=pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0); log("after outlier",len(pcd.points))
P=np.asarray(pcd.points); col=np.asarray(pcd.colors)
z=np.load(NPZ,allow_pickle=True); Ccam=z['poses'][:,:3,3]
pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
pcd.orient_normals_towards_camera_location(camera_location=Ccam.mean(0))
mesh,dens=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=DEPTH, scale=1.05, linear_fit=False)
dens=np.asarray(dens); log("poisson V",len(mesh.vertices),"F",len(mesh.triangles))
mesh.remove_vertices_by_mask(dens<np.quantile(dens,QCROP))
# crop to castle sphere
center=np.load(IN+".center.npy"); V=np.asarray(mesh.vertices); r=np.linalg.norm(V-center,axis=1)
Rc=np.percentile(np.linalg.norm(P-center,axis=1),98)
mesh.remove_vertices_by_mask(r>Rc)
mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
tl,cnt,_=mesh.cluster_connected_triangles(); tl=np.asarray(tl); cnt=np.asarray(cnt)
mesh.remove_triangles_by_mask(tl!=int(np.argmax(cnt))); mesh.remove_unreferenced_vertices()
# transfer color from cloud (nearest)
from scipy.spatial import cKDTree
tree=cKDTree(P); V=np.asarray(mesh.vertices); _,idx=tree.query(V,k=1)
mesh.vertex_colors=o3d.utility.Vector3dVector(col[idx])
V=np.asarray(mesh.vertices); ext=V.max(0)-V.min(0)
log("FINAL V",len(mesh.vertices),"F",len(np.asarray(mesh.triangles)),"ext",np.round(ext,3).tolist(),"watertight",mesh.is_watertight())
mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh(OUT, mesh)  # ply with vertex colors
import trimesh
tm=trimesh.Trimesh(vertices=V, faces=np.asarray(mesh.triangles), vertex_colors=(np.asarray(mesh.vertex_colors)*255).astype(np.uint8), process=False)
tm.export(OUT.replace(".ply",".glb")); tm.export(OUT.replace(".ply",".obj"))
log("wrote",OUT,"+ glb/obj DONE")
