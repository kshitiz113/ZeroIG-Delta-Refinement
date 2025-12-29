import torch.nn as nn

class RefinementNet(nn.Module):
    """
    Lightweight residual refinement network (U-Net style)
    Predicts ΔR for controlled correction:
    R_new = H3 + α * ΔR
    """

    def __init__(self, in_ch=3, base=32):
        super().__init__()

        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base, 3, 1, 1), nn.ReLU(True))
        self.enc2 = nn.Sequential(nn.Conv2d(base, base*2, 3, 1, 1), nn.ReLU(True))
        self.enc3 = nn.Sequential(nn.Conv2d(base*2, base*4, 3, 1, 1), nn.ReLU(True))

        self.bott = nn.Sequential(nn.Conv2d(base*4, base*4, 3, 1, 1), nn.ReLU(True))

        self.up3 = nn.Sequential(nn.Conv2d(base*4, base*2, 3, 1, 1), nn.ReLU(True))
        self.up2 = nn.Sequential(nn.Conv2d(base*2, base, 3, 1, 1), nn.ReLU(True))

        self.out = nn.Conv2d(base, in_ch, 3, 1, 1)

        self.pool = nn.AvgPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.e3p = nn.Conv2d(base*4, base*2, 1)
        self.e2p = nn.Conv2d(base*2, base, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bott(self.pool(e3))

        u3 = self.up3(self.up(b)) + self.e3p(e3)
        u2 = self.up2(self.up(u3)) + self.e2p(e2)
        u1 = self.up(u2)

        return self.out(u1 + e1)
