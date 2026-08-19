import sys, numpy as np
from plyfile import PlyData, PlyElement
IN=sys.argv[1]; OUTPLY=sys.argv[2]; OUTSPLAT=sys.argv[3]; NPZ=sys.argv[4]
def log(*a): print("[REORI]",*a); sys.stdout.flush()
ply=PlyData.read(IN); v=ply['vertex']; data=v.data
P=np.stack([data['x'],data['y'],data['z']],1).astype(np.float64); N=len(P); log("in",N)
# camera convergence center
z=np.load(NPZ,allow_pickle=True); poses=z['poses']; C=poses[:,:3,3]; D=poses[:,:3,2]; D/=np.linalg.norm(D,axis=1,keepdims=True)
A=np.zeros((3,3)); b=np.zeros(3)
for c,d in zip(C,D): M=np.eye(3)-np.outer(d,d); A+=M; b+=M@c
center=np.linalg.solve(A,b)
r=np.linalg.norm(P-center,axis=1); Rcrop=np.percentile(r,55)
keep=r<Rcrop; log("crop R",round(Rcrop,3),"kept",int(keep.sum()))
# RANSAC ground plane on cropped
Pc=P[keep]; rng=np.random.default_rng(0); best=None; bestn=0
for _ in range(400):
    s=Pc[rng.choice(len(Pc),3,replace=False)]; n=np.cross(s[1]-s[0],s[2]-s[0]); nn=np.linalg.norm(n)
    if nn<1e-9: continue
    n/=nn; d=-n@s[0]; dist=np.abs(Pc@n+d); c=int((dist<0.01).sum())
    if c>bestn: bestn=c; best=(n,d)
n,d0=best; n=n/np.linalg.norm(n)
log("ground normal",np.round(n,3).tolist(),"inliers",bestn,"tilt deg",round(np.degrees(np.arccos(abs(n[2]))),1))
# rotation n->+z
zt=np.array([0,0,1.0]); vv=np.cross(n,zt); s=np.linalg.norm(vv); cth=n@zt
if s<1e-8: R=np.eye(3)
else:
    vx=np.array([[0,-vv[2],vv[1]],[vv[2],0,-vv[0]],[-vv[1],vv[0],0]]); R=np.eye(3)+vx+vx@vx*((1-cth)/(s*s))
# ensure castle (bump) at +z: compare mean signed dist of far-from-plane pts
sd=(Pc@n+d0); far=np.abs(sd)>np.percentile(np.abs(sd),85)
if np.mean(sd[far])<0: R=np.diag([1,-1,-1.0])@R
Pr=P@R.T
# quaternion of R
def R2q(R):
    t=np.trace(R)
    if t>0: s=np.sqrt(t+1)*2; return np.array([0.25*s,(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s])
    i=np.argmax([R[0,0],R[1,1],R[2,2]])
    if i==0: s=np.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; return np.array([(R[2,1]-R[1,2])/s,0.25*s,(R[0,1]+R[1,0])/s,(R[0,2]+R[2,0])/s])
    if i==1: s=np.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; return np.array([(R[0,2]-R[2,0])/s,(R[0,1]+R[1,0])/s,0.25*s,(R[1,2]+R[2,1])/s])
    s=np.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; return np.array([(R[1,0]-R[0,1])/s,(R[0,2]+R[2,0])/s,(R[1,2]+R[2,1])/s,0.25*s])
qR=R2q(R); qR/=np.linalg.norm(qR)
def qmul(a,b):
    w1,x1,y1,z1=a; w2,x2,y2,z2=b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
# apply crop (keep) then rotate everything
sub=data[keep].copy(); Pk=Pr[keep]
# recenter: x,y median, z to min (sit on ground)
cx,cy=np.median(Pk[:,0]),np.median(Pk[:,1]); cz=np.percentile(Pk[:,2],1)
Pk[:,0]-=cx; Pk[:,1]-=cy; Pk[:,2]-=cz
sub['x'],sub['y'],sub['z']=Pk[:,0],Pk[:,1],Pk[:,2]
# rotate normals if present
if all(k in sub.dtype.names for k in ('nx','ny','nz')):
    Nn=np.stack([sub['nx'],sub['ny'],sub['nz']],1)@R.T; sub['nx'],sub['ny'],sub['nz']=Nn[:,0],Nn[:,1],Nn[:,2]
# rotate quats
q=np.stack([sub['rot_0'],sub['rot_1'],sub['rot_2'],sub['rot_3']],1).astype(np.float64)
q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-12
qn=np.array([qmul(qR,qi) for qi in q])
sub['rot_0'],sub['rot_1'],sub['rot_2'],sub['rot_3']=qn[:,0],qn[:,1],qn[:,2],qn[:,3]
# defloat: opacity + knn outlier
from scipy.spatial import cKDTree
alpha=1/(1+np.exp(-sub['opacity'])); m=alpha>0.12
idx=np.where(m)[0]; tree=cKDTree(Pk[idx]); dd,_=tree.query(Pk[idx],k=6); md=dd[:,1:].mean(1)
keep2=idx[md<np.quantile(md,0.98)*2.2]
sub=sub[keep2]; Pk=Pk[keep2]
log("final splats",len(sub),"bbox",np.round(Pk.min(0),3).tolist(),np.round(Pk.max(0),3).tolist())
PlyData([PlyElement.describe(sub,'vertex')],text=False).write(OUTPLY); log("wrote",OUTPLY)
# .splat export
C0=0.28209479177387814
xyz=np.stack([sub['x'],sub['y'],sub['z']],1).astype(np.float32)
sc=np.exp(np.stack([sub['scale_0'],sub['scale_1'],sub['scale_2']],1)).astype(np.float32)
rgb=np.clip((0.5+C0*np.stack([sub['f_dc_0'],sub['f_dc_1'],sub['f_dc_2']],1))*255,0,255).astype(np.uint8)
a2=(1/(1+np.exp(-sub['opacity']))*255).clip(0,255).astype(np.uint8)
qq=np.stack([sub['rot_0'],sub['rot_1'],sub['rot_2'],sub['rot_3']],1); qq/=np.linalg.norm(qq,axis=1,keepdims=True)+1e-12
qb=np.clip(qq*128+128,0,255).astype(np.uint8)
rec=np.zeros(len(sub),dtype=[('p','<f4',3),('s','<f4',3),('c','u1',4),('r','u1',4)])
rec['p']=xyz; rec['s']=sc; rec['c']=np.concatenate([rgb,a2[:,None]],1); rec['r']=qb
open(OUTSPLAT,'wb').write(rec.tobytes()); log("wrote",OUTSPLAT,"DONE")
