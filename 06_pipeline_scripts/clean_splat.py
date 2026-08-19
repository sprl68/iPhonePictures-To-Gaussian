import sys, numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
IN=sys.argv[1]; OUTPLY=sys.argv[2]; OUTSPLAT=sys.argv[3]
def log(*a): print("[CLEAN]",*a); sys.stdout.flush()
ply=PlyData.read(IN); v=ply['vertex']; data=v.data; names=data.dtype.names
N=len(data); log("in splats",N)
xyz=np.stack([data['x'],data['y'],data['z']],1)
op=data['opacity']; alpha=1/(1+np.exp(-op))
sc=np.stack([data['scale_0'],data['scale_1'],data['scale_2']],1); scale=np.exp(sc)
keep=np.ones(N,bool)
# 1) opacity prune
keep &= alpha>0.10
# 2) giant splats (needles/floaters)
smax=scale.max(1); thr=np.quantile(smax[keep],0.995); keep &= smax<thr
# 3) spatial floaters: robust bbox (median +- 4*MAD) then knn outlier
med=np.median(xyz,0); mad=np.median(np.abs(xyz-med),0)+1e-6
keep &= np.all(np.abs(xyz-med) < 6*1.4826*mad, axis=1)
idx=np.where(keep)[0]
tree=cKDTree(xyz[idx]); d,_=tree.query(xyz[idx], k=6)
md=d[:,1:].mean(1); dthr=np.quantile(md,0.98)
keep2=md<dthr*2.0
final_idx=idx[keep2]
log("kept",len(final_idx),"of",N,f"({100*len(final_idx)/N:.1f}%)")
kept=data[final_idx]
# write cleaned ply (same schema)
el=PlyElement.describe(kept,'vertex'); PlyData([el],text=False).write(OUTPLY)
log("wrote",OUTPLY)
# ---- convert to .splat (antimatter15) ----
C0=0.28209479177387814
xyz2=np.stack([kept['x'],kept['y'],kept['z']],1).astype(np.float32)
sc2=np.exp(np.stack([kept['scale_0'],kept['scale_1'],kept['scale_2']],1)).astype(np.float32)
rgb=(0.5 + C0*np.stack([kept['f_dc_0'],kept['f_dc_1'],kept['f_dc_2']],1))
rgb=np.clip(rgb*255,0,255).astype(np.uint8)
a2=(1/(1+np.exp(-kept['opacity']))*255).clip(0,255).astype(np.uint8)
q=np.stack([kept['rot_0'],kept['rot_1'],kept['rot_2'],kept['rot_3']],1)
q=q/ (np.linalg.norm(q,axis=1,keepdims=True)+1e-9)
qb=np.clip((q*128+128),0,255).astype(np.uint8)
buf=bytearray()
rec=np.zeros(len(xyz2),dtype=[('p','<f4',3),('s','<f4',3),('c','u1',4),('r','u1',4)])
rec['p']=xyz2; rec['s']=sc2; rec['c']=np.concatenate([rgb,a2[:,None]],1); rec['r']=qb
open(OUTSPLAT,'wb').write(rec.tobytes())
log("wrote",OUTSPLAT,"bytes/splat",rec.dtype.itemsize)
