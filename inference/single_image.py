import torch
from models.zeroig import load_zeroig
from models.refinement import RefinementNet
from utils.image_io import to_tensor, to_uint8
from utils.postprocess import gray_world, unsharp_mask

def enhance(image, device, weights):
    zero = load_zeroig(device, weights)
    refine = RefinementNet().to(device).eval()

    inp = to_tensor(image, device)

    with torch.no_grad():
        h3 = torch.clamp(zero(inp)[13], 0, 1)
        refined = torch.clamp(h3 + 0.6 * refine(h3), 0, 1)

    h3_np = gray_world(to_uint8(h3))
    refined_np = gray_world(to_uint8(refined))
    final = unsharp_mask(refined_np)

    return h3_np, refined_np, final
