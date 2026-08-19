import sys, numpy as np, open3d as o3d
IN=sys.argv[1]; OUT=sys.argv[2]
NPZ="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out/mast3r2_cameras.npz"
def log(*a): print("[CAMUP]",*a); sys.stdout.flush()
z=np.load(NPZ,allow_pickle=True); poses=z["poses"]  # cam2world, OpenCV (x right, y down, z fwd)
C=poses[:,:3,3]; Rc=poses[:,:3,:3]
# world-up per camera = image-up = -Y_cam axis in world
ups=-Rc[:,:,1]; ups/=np.linalg.norm(ups,axis=1,keepdims=True)
up=ups.mean(0); up/=np.linalg.norm(up)
# castle centroid = convergence of view rays (z_cam forward)
D=Rc[:,:,2]; D/=np.linalg.norm(D,axis=1,keepdims=True)
A=np.zeros((3,3)); b=np.zeros(3)
for c,d in zip(C,D): M=np.eye(3)-np.outer(d,d); A+=M; b+=M@c
ctr=np.linalg.solve(A,b)
# sign: cameras are above castle -> up should point castle->cameras
if np.dot(up, (C-ctr).mean(0))<0: up=-up
# elevation of cameras above castle (angle over horizon plane), and distance
v=C-ctr; dist=np.linalg.norm(v,axis=1); vn=v/dist[:,None]
elev=np.degrees(np.arcsin(np.clip(vn@up,-1,1)))
log("up",np.round(up,3).tolist())
log("cam elevation deg mean",round(float(elev.mean()),1),"range",round(float(elev.min()),1),round(float(elev.max()),1))
log("cam dist mean",round(float(dist.mean()),3),"centroid",np.round(ctr,3).tolist())
# rotation up->+Z
zt=np.array([0,0,1.0]); vv=np.cross(up,zt); s=np.linalg.norm(vv); c=up@zt
R=np.eye(3) if s<1e-8 else np.eye(3)+np.array([[0,-vv[2],vv[1]],[vv[2],0,-vv[0]],[-vv[1],vv[0],0]])+(np.array([[0,-vv[2],vv[1]],[vv[2],0,-vv[0]],[-vv[1],vv[0],0]])@np.array([[0,-vv[2],vv[1]],[vv[2],0,-vv[0]],[-vv[1],vv[0],0]]))*((1-c)/(s*s))
# build 4x4 world transform: translate centroid to origin, rotate, then drop base to z=0 later
T=np.eye(4); T[:3,:3]=R; T[:3,3]=-R@ctr
m=o3d.io.read_triangle_mesh(IN); V=np.asarray(m.vertices)
Vr=(V@R.T)-R@ctr
zmin=np.percentile(Vr[:,2],1); Vr[:,2]-=zmin; T[2,3]-=zmin
m.vertices=o3d.utility.Vector3dVector(Vr); m.compute_vertex_normals()
log("reoriented ext",np.round(Vr.max(0)-Vr.min(0),3).tolist())
o3d.io.write_triangle_mesh(OUT,m)
np.save(OUT+".T4.npy",T)
np.save(OUT+".meta.npy",np.array([float(elev.mean()),float(dist.mean())]))
log("wrote",OUT,"+T4")
