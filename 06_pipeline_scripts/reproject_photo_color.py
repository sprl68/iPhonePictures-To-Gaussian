import numpy as np, cv2, trimesh, os
IN="/SharedStorage/AI/castillo_deepdive/deepdive/recon/mesh_dense/castle_filled.ply"
OUT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/mesh_dense/castle_filled_photocol.ply"
NPZ="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out/mast3r2_cameras.npz"
IMGDIR="/SharedStorage/AI/castillo_deepdive/deepdive/recon/inpainted_fine"
def log(*a): print("[REPROJ]",*a); sys.stdout.flush()
import sys
m=trimesh.load(IN, process=False)
V=np.asarray(m.vertices); Nrm=np.asarray(m.vertex_normals)
z=np.load(NPZ,allow_pickle=True); poses=z["poses"]; focals=z["focals"].reshape(-1); HW=z["procHW"]; names=[str(n) for n in z["names"]]
acc=np.zeros((len(V),3)); wsum=np.zeros(len(V))
for i,nm in enumerate(names):
    ip=os.path.join(IMGDIR, nm)
    if not os.path.exists(ip): continue
    img=cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB); IH,IW=img.shape[:2]
    procH,procW=int(HW[i][0]),int(HW[i][1])
    f=float(focals[i])*(IW/float(procW)); cx,cy=IW/2.0,IH/2.0
    M=poses[i]; R=M[:3,:3]; t=M[:3,3]
    Rt=R.T; camC=t
    Xc=(V-camC)@Rt.T   # world->cam (cam2world inverse): x_cam = R^T (X - t)
    zc=Xc[:,2]; front=zc>1e-4
    u=(f*Xc[:,0]/np.where(zc==0,1,zc))+cx; v=(f*Xc[:,1]/np.where(zc==0,1,zc))+cy
    inb=front&(u>=0)&(u<IW-1)&(v>=0)&(v<IH-1)
    # view weight: surface facing camera
    dirC=(camC-V); dirC/=np.linalg.norm(dirC,axis=1,keepdims=True)+1e-9
    facing=np.einsum('ij,ij->i',Nrm,dirC)
    w=np.clip(np.abs(facing),0,1)**2 + 0.02
    sel=inb&(w>0)
    ui=u[sel].astype(np.int32); vi=v[sel].astype(np.int32)
    col=img[vi,ui].astype(np.float64)
    acc[sel]+=col*w[sel,None]; wsum[sel]+=w[sel]
    log(nm,"contributed",int(sel.sum()))
have=wsum>0
colv=np.zeros((len(V),3),np.uint8)
colv[have]=np.clip(acc[have]/wsum[have,None],0,255).astype(np.uint8)
# fill missing from nearest having
if (~have).any():
    from scipy.spatial import cKDTree
    tr=cKDTree(V[have]); _,idx=tr.query(V[~have],k=1); colv[~have]=colv[have][idx]
m.visual.vertex_colors=np.concatenate([colv,np.full((len(V),1),255,np.uint8)],1)
m.export(OUT)
log("missing verts",int((~have).sum()),"wrote",OUT)
