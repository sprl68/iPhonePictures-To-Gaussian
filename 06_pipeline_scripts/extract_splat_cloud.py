import numpy as np
from plyfile import PlyData
IN="/SharedStorage/AI/castillo_deepdive/deepdive/recon/final_deliverable/castillo_splat_BEST.ply"
OUT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/mesh_dense/splat_cloud.ply"
NPZ="/SharedStorage/AI/castillo_deepdive/deepdive/recon/out/mast3r2_cameras.npz"
d=PlyData.read(IN)['vertex'].data
P=np.stack([d['x'],d['y'],d['z']],1).astype(np.float64)
alpha=1/(1+np.exp(-d['opacity']))
smax=np.exp(np.stack([d['scale_0'],d['scale_1'],d['scale_2']],1)).max(1)
C0=0.28209479177387814
rgb=np.clip((0.5+C0*np.stack([d['f_dc_0'],d['f_dc_1'],d['f_dc_2']],1))*255,0,255).astype(np.uint8)
# filter: solid gaussians (opaque, not giant floaters)
keep=(alpha>0.3) & (smax<np.quantile(smax,0.98))
# crop to castle via camera convergence
z=np.load(NPZ,allow_pickle=True); Cc=z['poses'][:,:3,3]; Dd=z['poses'][:,:3,2]; Dd/=np.linalg.norm(Dd,axis=1,keepdims=True)
A=np.zeros((3,3)); b=np.zeros(3)
for c,dv in zip(Cc,Dd): M=np.eye(3)-np.outer(dv,dv); A+=M; b+=M@c
center=np.linalg.solve(A,b); r=np.linalg.norm(P-center,axis=1)
keep &= r<np.percentile(r,55)
P=P[keep]; rgb=rgb[keep]
print("kept",len(P),"of",len(d),"center",np.round(center,3).tolist())
with open(OUT,"wb") as f:
    f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode())
    a=np.zeros(len(P),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('r','u1'),('g','u1'),('b','u1')])
    a['x'],a['y'],a['z']=P[:,0],P[:,1],P[:,2]; a['r'],a['g'],a['b']=rgb[:,0],rgb[:,1],rgb[:,2]
    f.write(a.tobytes())
np.save(OUT+".center.npy", center)
print("wrote",OUT)
