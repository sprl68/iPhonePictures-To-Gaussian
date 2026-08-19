import sys, numpy as np, open3d as o3d
IN=sys.argv[1]; OUT=sys.argv[2]
def log(*a): print("[ZUP]",*a); sys.stdout.flush()
m=o3d.io.read_triangle_mesh(IN); V=np.asarray(m.vertices)
# RANSAC ground plane
rng=np.random.default_rng(0); best=None; bestn=0
idx=rng.choice(len(V),min(40000,len(V)),replace=False); Vs=V[idx]
for _ in range(500):
    s=Vs[rng.choice(len(Vs),3,replace=False)]; n=np.cross(s[1]-s[0],s[2]-s[0]); nn=np.linalg.norm(n)
    if nn<1e-9: continue
    n/=nn; d=-n@s[0]; c=int((np.abs(Vs@n+d)<0.008).sum())
    if c>bestn: bestn=c; best=(n,d)
n,d0=best; n/=np.linalg.norm(n)
log("ground normal",np.round(n,3).tolist(),"tilt deg",round(np.degrees(np.arccos(abs(n[2]))),1))
zt=np.array([0,0,1.0]); vv=np.cross(n,zt); s=np.linalg.norm(vv); c=n@zt
R=np.eye(3) if s<1e-8 else np.eye(3)+np.array([[0,-vv[2],vv[1]],[vv[2],0,-vv[0]],[-vv[1],vv[0],0]])+ (np.array([[0,-vv[2],vv[1]],[vv[2],0,-vv[0]],[-vv[1],vv[0],0]])@np.array([[0,-vv[2],vv[1]],[vv[2],0,-vv[0]],[-vv[1],vv[0],0]]))*((1-c)/(s*s))
Vr=V@R.T
sd=(V@n+d0); far=np.abs(sd)>np.percentile(np.abs(sd),85)
if np.mean(sd[far])<0: R=np.diag([1,-1,-1.0])@R; Vr=V@R.T
Vr[:,0]-=np.median(Vr[:,0]); Vr[:,1]-=np.median(Vr[:,1]); Vr[:,2]-=np.percentile(Vr[:,2],1)
m.vertices=o3d.utility.Vector3dVector(Vr); m.compute_vertex_normals()
log("reoriented ext",np.round(Vr.max(0)-Vr.min(0),3).tolist())
o3d.io.write_triangle_mesh(OUT,m); log("wrote",OUT)
