import torch
from model import Network

def load_zeroig(device, weight_paths):
    model = Network().to(device).eval()
    for w in weight_paths:
        try:
            model.load_state_dict(torch.load(w, map_location=device))
            print(f"Loaded ZeroIG weights: {w}")
            break
        except:
            continue
    return model
