#!/usr/bin/env python3
"""Genera máscaras de personas para entrenamiento 3DGS.
Blanco (255) = usar píxel, Negro (0) = ignorar (personas + dilatación).
Uso: python make_masks.py <dir_imagenes> <dir_salida>"""
import sys, os
import numpy as np
import cv2
from ultralytics import YOLO

img_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
model = YOLO("yolo11x-seg.pt")  # se descarga solo la primera vez

DILATE_PX = 25
PERSON_CLS = 0

for name in sorted(os.listdir(img_dir)):
    if not name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    path = os.path.join(img_dir, name)
    res = model(path, imgsz=1920, conf=0.2, verbose=False)[0]
    H, W = res.orig_shape
    mask = np.full((H, W), 255, np.uint8)
    n_person = 0
    if res.masks is not None:
        for seg, cls in zip(res.masks.data.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            if int(cls) == PERSON_CLS:
                m = cv2.resize(seg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                mask[m > 0] = 0
                n_person += 1
    if DILATE_PX > 0:
        # erosionar el blanco = dilatar la zona ignorada
        mask = cv2.erode(mask, np.ones((DILATE_PX, DILATE_PX), np.uint8))
    out = os.path.join(out_dir, os.path.splitext(name)[0] + ".png")
    cv2.imwrite(out, mask)
    pct = 100 * (mask == 0).mean()
    print(f"{name}: {n_person} personas, {pct:.1f}% enmascarado -> {out}")
print("Listo. Revisa visualmente 2-3 máscaras antes de entrenar.")
