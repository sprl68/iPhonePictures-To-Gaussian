import cv2, numpy as np, glob, os
IMGDIR="/SharedStorage/AI/castillo_deepdive/deepdive/scene/images"
MASKDIR="/SharedStorage/AI/castillo_deepdive/deepdive/scene/masks"
OUT="/SharedStorage/AI/castillo_deepdive/deepdive/recon/inpainted"; os.makedirs(OUT,exist_ok=True)
paths=sorted(glob.glob(f"{IMGDIR}/*.jpeg")+glob.glob(f"{IMGDIR}/*.jpg"))
for p in paths:
    n=os.path.splitext(os.path.basename(p))[0]
    img=cv2.imread(p); H,W=img.shape[:2]
    mp=f"{MASKDIR}/{n}.png"
    if not os.path.exists(mp):
        cv2.imwrite(f"{OUT}/{n}.png",img); continue
    m=cv2.resize(cv2.imread(mp,0),(W,H),interpolation=cv2.INTER_NEAREST)
    black=float((m<127).mean())   # white=keep, black=person(ignore)
    person=(m<127).astype(np.uint8)*255
    person=cv2.dilate(person,np.ones((25,25),np.uint8),iterations=1)
    out=cv2.inpaint(img,person,inpaintRadius=8,flags=cv2.INPAINT_TELEA)
    cv2.imwrite(f"{OUT}/{n}.png",out)
    print(n,"person_frac",round(black,3),"->inpainted")
print("done",len(paths))
