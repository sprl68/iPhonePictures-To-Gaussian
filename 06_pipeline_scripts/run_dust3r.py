import sys, os, numpy as np, torch, glob, cv2
sys.path.insert(0, "/SharedStorage/AI/castillo_deepdive/deepdive/recon/dust3r")
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode

IMGDIR="/SharedStorage/AI/castillo_deepdive/deepdive/scene/images"
MASKDIR="/SharedStorage/AI/castillo_deepdive/deepdive/scene/masks"
CKPT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/checkpoints/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
OUT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out"; os.makedirs(OUT, exist_ok=True)
NITER=int(sys.argv[1]) if len(sys.argv)>1 else 300
dev="cuda"
def log(*a): print("[DUST3R]",*a); sys.stdout.flush()

imgs_paths=sorted(glob.glob(os.path.join(IMGDIR,"*.jpeg"))+glob.glob(os.path.join(IMGDIR,"*.jpg")))
log("images",len(imgs_paths))
model=AsymmetricCroCo3DStereo.from_pretrained(CKPT).to(dev)
log("model loaded")
images=load_images(imgs_paths, size=512, verbose=False)
pairs=make_pairs(images, scene_graph='complete', prefilter=None, symmetrize=True)
log("pairs",len(pairs),"-> inference")
out=inference(pairs, model, dev, batch_size=1, verbose=False)
log("inference done -> global align",NITER,"iters")
scene=global_aligner(out, device=dev, mode=GlobalAlignerMode.PointCloudOptimizer)
loss=scene.compute_global_alignment(init='mst', niter=NITER, schedule='cosine', lr=0.01)
log("align loss",float(loss))

imgs=scene.imgs
focals=scene.get_focals().detach().cpu().numpy()
poses=scene.get_im_poses().detach().cpu().numpy()
pts3d=[p.detach().cpu().numpy() for p in scene.get_pts3d()]
conf=[m.detach().cpu().numpy() for m in scene.get_masks()]
np.savez(os.path.join(OUT,"dust3r_cameras.npz"), focals=focals, poses=poses,
         names=[os.path.basename(p) for p in imgs_paths])

allP=[]; allC=[]
for i,name in enumerate([os.path.basename(p) for p in imgs_paths]):
    H,W=imgs[i].shape[:2]
    cmask=conf[i]
    # person mask (white=keep). resize to HxW
    mp=os.path.join(MASKDIR, os.path.splitext(name)[0]+".png")
    if os.path.exists(mp):
        pm=cv2.imread(mp,0); pm=cv2.resize(pm,(W,H),interpolation=cv2.INTER_NEAREST)>127
    else:
        pm=np.ones((H,W),bool)
    keep=cmask & pm
    P=pts3d[i][keep]; C=(imgs[i][keep]*255).astype(np.uint8)
    allP.append(P); allC.append(C)
    log(f"  {name} kept {int(keep.sum())}/{H*W}")
P=np.concatenate(allP); C=np.concatenate(allC)
log("total pts",len(P),"bbox min",np.round(P.min(0),3).tolist(),"max",np.round(P.max(0),3).tolist())

# write colored PLY
ply=os.path.join(OUT,"dust3r_dense.ply")
with open(ply,"wb") as f:
    hdr=f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    f.write(hdr.encode())
    arr=np.empty(len(P),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
    arr['x'],arr['y'],arr['z']=P[:,0],P[:,1],P[:,2]; arr['r'],arr['g'],arr['b']=C[:,0],C[:,1],C[:,2]
    f.write(arr.tobytes())
log("wrote",ply,"DONE")
