import sys, numpy as np, open3d as o3d
IN="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out/dust3r_dense_ip.ply"
NPZ="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out/dust3r_ip_cameras.npz"
OUT=sys.argv[1]
RADF=float(sys.argv[2]) if len(sys.argv)>2 else 0.22
DEPTH=int(sys.argv[3]) if len(sys.argv)>3 else 10
QCROP=float(sys.argv[4]) if len(sys.argv)>4 else 0.06
def log(*a): print("[POIS]",*a); sys.stdout.flush()

pcd=o3d.io.read_point_cloud(IN); P=np.asarray(pcd.points)
diag=np.linalg.norm(P.max(0)-P.min(0)); log("cloud",len(P),"diag",round(diag,3))
# camera convergence center
z=np.load(NPZ,allow_pickle=True); poses=z["poses"]
C=poses[:,:3,3]; D=poses[:,:3,2]; D=D/np.linalg.norm(D,axis=1,keepdims=True)
A=np.zeros((3,3)); b=np.zeros(3)
for c,d in zip(C,D):
    M=np.eye(3)-np.outer(d,d); A+=M; b+=M@c
center=np.linalg.solve(A,b); log("cam center",np.round(center,3).tolist(),"cams span",round(np.linalg.norm(C.max(0)-C.min(0)),3))
# crop sphere around center
R=RADF*diag; r=np.linalg.norm(P-center,axis=1); keep=r<R
pcd=pcd.select_by_index(np.where(keep)[0]); log("after crop R=%.3f"%R, len(pcd.points))
# outlier removal
pcd,_=pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0); log("after outlier",len(pcd.points))
# voxel downsample for speed
vox=diag/900.0; pcd=pcd.voxel_down_sample(vox); log("after voxel %.4f"%vox, len(pcd.points))
# normals oriented toward cameras (outward)
pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
pcd.orient_normals_towards_camera_location(camera_location=C.mean(0))
mesh,dens=o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=DEPTH, scale=1.05, linear_fit=False)
dens=np.asarray(dens); log("poisson V",len(mesh.vertices),"F",len(mesh.triangles))
mesh.remove_vertices_by_mask(dens<np.quantile(dens,QCROP))
# crop mesh to same sphere (drop extrapolated balloon)
V=np.asarray(mesh.vertices); rr=np.linalg.norm(V-center,axis=1)
mesh.remove_vertices_by_mask(rr>R*1.05)
mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
tl,cnt,_=mesh.cluster_connected_triangles(); tl=np.asarray(tl); cnt=np.asarray(cnt)
mesh.remove_triangles_by_mask(tl!=int(np.argmax(cnt))); mesh.remove_unreferenced_vertices()
V=np.asarray(mesh.vertices); ext=V.max(0)-V.min(0)
log("FINAL V",len(mesh.vertices),"F",len(np.asarray(mesh.triangles)),"ext",np.round(ext,3).tolist())
log("watertight",mesh.is_watertight())
o3d.io.write_triangle_mesh(OUT, mesh); log("wrote",OUT)
np.save(OUT+".center.npy", center)
