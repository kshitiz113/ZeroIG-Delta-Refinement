import numpy as np
import cv2

def gray_world(img):
    img = img.astype(np.float32)
    avg = img.mean(axis=(0,1))
    gray = avg.mean()
    img *= gray / avg
    return np.clip(img, 0, 255).astype(np.uint8)

def unsharp_mask(img, strength=0.25):
    """
    R' = R + α (R - G(R))
    """
    blur = cv2.GaussianBlur(img, (0,0), 1.2)
    sharp = cv2.addWeighted(img, 1+strength, blur, -strength, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)
