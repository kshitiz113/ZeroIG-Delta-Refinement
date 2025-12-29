import torch
from models.refinement import RefinementNet
from utils.postprocess import gray_world, unsharp_mask
from utils.image_io import to_uint8

ALPHA_REFINE = 0.6
ALPHA_SHARP = 0.25

class EnhancementPipeline:
    """
    ZERO-IG + Custom Refinement + Unsharp Mask
    """

    def __init__(self, zeroig_model, device):
        self.zeroig = zeroig_model
        self.device = device
        self.refiner = RefinementNet().to(device).eval()

    @torch.no_grad()
    def enhance(self, inp_tensor):
        """
        inp_tensor: [1,3,H,W] in 0..1
        """
        outs = self.zeroig(inp_tensor)
        h3 = torch.clamp(outs[13], 0.0, 1.0)

        # ΔR refinement
        delta_r = self.refiner(h3)
        refined = torch.clamp(h3 + ALPHA_REFINE * delta_r, 0.0, 1.0)

        # To images
        h3_np = gray_world(to_uint8(h3))
        ref_np = gray_world(to_uint8(refined))
        sharp_np = unsharp_mask(ref_np, strength=ALPHA_SHARP)

        return h3_np, ref_np, sharp_np
