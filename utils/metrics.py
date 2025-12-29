import numpy as np
from math import log10
from skimage.metrics import structural_similarity as ssim

def PSNR(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32))**2)
    return 100 if mse == 0 else 20 * log10(255.0 / np.sqrt(mse))

def SSIM(a, b):
    return ssim(a, b, channel_axis=2, data_range=255)
