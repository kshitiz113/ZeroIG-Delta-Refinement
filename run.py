import torch
from utils.image_io import load_rgb
from inference.single_image import enhance

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = [
    "weights/LOL.pt",
    "weights/LSRW-Huawei.pt",
    "weights/LSRW-Nikon.pt"
]

img = load_rgb("data/low_light/sample.jpg")

h3, refined, final = enhance(img, device, weights)

print("Enhancement complete.")
