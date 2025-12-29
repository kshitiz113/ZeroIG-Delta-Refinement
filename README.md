# ZeroIG Delta Refinement

This project extends the original **ZERO-IG** low-light image enhancement
framework with two key delta improvements that increase perceptual quality
and quantitative performance.

---

##  Delta Contributions

### 1. Custom Residual Refinement (ΔR)
We introduce a lightweight refinement network that predicts a pixel-wise
correction term:

R_new = H3 + α · ΔR  (α = 0.6)

This preserves ZERO-IG’s global illumination while improving local textures.

---

### 2. Unsharp Mask Sharpening
To restore high-frequency details lost due to over-smoothing, we apply
unsharp masking:

R' = R + α_s (R − G(R))  (α_s = 0.25)

This improves edge clarity and local contrast.

---

##  Benefits
- Restores fine textures
- Improves PSNR and SSIM
- Produces sharper, more natural images
- Lightweight and zero-shot friendly

---

## 🛠 Run
```bash
python run.py
