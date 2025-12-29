import cv2
import torch
import numpy as np

def load_rgb(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def to_tensor(img, device):
    return torch.from_numpy(img/255.).float().permute(2,0,1).unsqueeze(0).to(device)

def to_uint8(t):
    img = t.squeeze().permute(1,2,0).cpu().numpy() * 255
    return np.clip(img, 0, 255).astype(np.uint8)
