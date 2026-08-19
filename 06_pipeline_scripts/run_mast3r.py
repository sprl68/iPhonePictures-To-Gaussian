import sys, os, numpy as np, torch, glob, cv2
import sys as _s; _s.path.insert(0,"/SharedStorage/AI/castillo_deepdive/deepdive/recon/mast3r"); _s.path.insert(0,"/SharedStorage/AI/castillo_deepdive/deepdive/recon/dust3r")
from dust3r.inference import inference
from mast3r.model import AsymmetricMASt3R
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

IMGDIR="/SharedStorage/AI/castillo_deepdive/deepdive/recon/inpainted"
CKPT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/checkpoints/MASt3R_metric.pth"
DST="/SharedStorage/AI/castillo_deepdive/deepdive/recon/colmap_mast3r"
OUT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out"
os.makedirs(f"{DST}/sparse/0",exist_ok=True); os.makedirs(f"{DST}/images",exist_ok=True); os.makedirs(OUT,exist_ok=True)
SIZE=512; dev="cuda"
def log(*a): print("[MAST3R]",*a); sys.stdout.flush()
def R2q(R):
    t=np.trace(R)
    if t>0: s=np.sqrt(t+1)*2; return np.array([0.25*s,(R[2,1]-R[1,2])/s,(R[0,2]-R[2,0])/s,(R[1,0]-R[0,1])/s])
    if R[0,0]>R[1,1] and R[0,0]>R[2,2]: s=np.sqrt(1+R[0,0]-R[1,1]-R[2,2])*2; return np.array([(R[2,1]-R[1,2])/s,0.25*s,(R[0,1]+R[1,0])/s,(R[0,2]+R[2,0])/s])
    if R[1,1]>R[2,2]: s=np.sqrt(1+R[1,1]-R[0,0]-R[2,2])*2; return np.array([(R[0,2]-R[2,0])/s,(R[0,1]+R[1,0])/s,0.25*s,(R[1,2]+R[2,1])/s])
    s=np.sqrt(1+R[2,2]-R[0,0]-R[1,1])*2; return np.array([(R[1,0]-R[0,1])/s,(R[0,2]+R[2,0])/s,(R[1,2]+R[2,1])/s,0.25*s])

paths=sorted(glob.glob(f"{IMGDIR}/*.png"))
model=AsymmetricMASt3R.from_pretrained(CKPT).to(dev)
images=load_images(paths, size=SIZE, verbose=False)
pairs=make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
out=inference(pairs, model, dev, batch_size=1, verbose=False)
scene=global_aligner(out, device=dev, mode=GlobalAlignerMode.PointCloudOptimizer)
scene.compute_global_alignment(init='mst', niter=400, schedule='cosine', lr=0.01)
imgs=scene.imgs
focals=scene.get_focals().detach().cpu().numpy().reshape(-1)
poses=scene.get_im_poses().detach().cpu().numpy()
pts3d=[p.detach().cpu().numpy() for p in scene.get_pts3d()]
conf=[m.detach().cpu().numpy() for m in scene.get_masks()]
np.savez(f"{OUT}/mast3r_cameras.npz", focals=focals, poses=poses,
         procHW=np.array([im.shape[:2] for im in imgs]), names=[os.path.basename(p) for p in paths])

camf=open(f"{DST}/sparse/0/cameras.txt","w"); imf=open(f"{DST}/sparse/0/images.txt","w")
allP=[]; allC=[]
for i,p in enumerate(paths):
    name=os.path.basename(p); procH,procW=imgs[i].shape[:2]
    orig=cv2.imread(p); OH,OW=orig.shape[:2]
    s=1600.0/max(OH,OW); TW,TH=int(round(OW*s)),int(round(OH*s)); orig=cv2.resize(orig,(TW,TH))
    rgba=np.dstack([orig,np.full((TH,TW),255,np.uint8)])
    cv2.imwrite(f"{DST}/images/{name}",rgba)
    f=float(focals[i])*(TW/float(procW)); camf.write(f"{i+1} PINHOLE {TW} {TH} {f} {f} {TW/2} {TH/2}\n")
    Rc=poses[i][:3,:3]; tc=poses[i][:3,3]; Rwc=Rc.T; twc=-Rwc@tc; q=R2q(Rwc)
    imf.write(f"{i+1} {q[0]} {q[1]} {q[2]} {q[3]} {twc[0]} {twc[1]} {twc[2]} {i+1} {name}\n\n")
    keep=conf[i]>0.0
    allP.append(pts3d[i][keep]); allC.append((imgs[i][keep]*255).astype(np.uint8))
camf.close(); imf.close()
P=np.concatenate(allP); C=np.concatenate(allC)
log("dense pts (kid-free)",len(P))
# full dense cloud for Poisson
with open(f"{OUT}/dust3r_dense_mast3r.ply","wb") as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    a=np.zeros(len(P),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
    a['x'],a['y'],a['z']=P[:,0],P[:,1],P[:,2]; a['r'],a['g'],a['b']=C[:,0],C[:,1],C[:,2]
    f.write(a.tobytes())
# colmap init points subsample 400k
if len(P)>400000:
    idx=np.random.choice(len(P),400000,replace=False); Ps,Cs=P[idx],C[idx]
else: Ps,Cs=P,C
with open(f"{DST}/sparse/0/points3D.txt","w") as pf:
    for j in range(len(Ps)):
        pf.write(f"{j+1} {Ps[j,0]} {Ps[j,1]} {Ps[j,2]} {int(Cs[j,0])} {int(Cs[j,1])} {int(Cs[j,2])} 0\n")
log("wrote colmap_ip + dense_ip.ply + cameras.npz DONE")
