import cv2, numpy as np, os, glob
PM="/SharedStorage/AI/castillo_deepdive/deepdive/recon/mesh_dense/pm"
PHOTO="/SharedStorage/AI/castillo_deepdive/deepdive/scene/images"
OUT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/mesh_dense/pm"
for t in ["IMG_1671","IMG_1673","IMG_1680"]:
    mp=f"{PM}/mesh_{t}.png"
    if not os.path.exists(mp): continue
    m=cv2.imread(mp,cv2.IMREAD_UNCHANGED); H,W=m.shape[:2]
    ph=None
    for e in (".jpeg",".jpg"):
        if os.path.exists(f"{PHOTO}/{t}{e}"): ph=f"{PHOTO}/{t}{e}"
    photo=cv2.resize(cv2.imread(ph),(W,H))
    if m.shape[2]==4:
        a=(m[:,:,3:4].astype(np.float32)/255.0)*0.6
        blend=(photo*(1-a)+m[:,:,:3]*a).astype(np.uint8)
    else:
        blend=cv2.addWeighted(photo,0.5,m,0.5,0)
    cv2.imwrite(f"{OUT}/overlay_{t}.png",blend)
    # side by side photo | mesh
    sbs=np.hstack([photo, np.full((H,4,3),255,np.uint8), (m[:,:,:3] if m.shape[2]==4 else m)])
    cv2.imwrite(f"{OUT}/sbs_{t}.png",sbs)
    print("overlay+sbs",t)
