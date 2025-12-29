import os, glob
import torch
import pandas as pd
import cv2

from models.zeroig import load_zeroig
from pipeline.enhancer import EnhancementPipeline
from utils.image_io import load_rgb, to_tensor
from utils.metrics import PSNR, SSIM

class BatchFolderProcessor:
    """
    Processes a folder of images and computes PSNR/SSIM
    """

    def __init__(
        self,
        low_light_dir,
        gt_dir,
        output_dir,
        weights
    ):
        self.low_light_dir = low_light_dir
        self.gt_dir = gt_dir
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.zeroig = load_zeroig(self.device, weights)
        self.pipeline = EnhancementPipeline(self.zeroig, self.device)

        os.makedirs(self.output_dir, exist_ok=True)

    def _list_images(self, folder):
        imgs = []
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            imgs += glob.glob(os.path.join(folder, "**", ext), recursive=True)
        return sorted(imgs)

    def run(self):
        low_imgs = self._list_images(self.low_light_dir)
        gt_imgs  = self._list_images(self.gt_dir)

        results = []

        print(f"🔹 Found {len(low_imgs)} images")

        for idx, low_path in enumerate(low_imgs, 1):
            name = os.path.basename(low_path)

            # match GT by filename
            gt_match = [g for g in gt_imgs if os.path.basename(g) == name]
            if not gt_match:
                print(f"⚠️ GT missing: {name}")
                continue

            gt_path = gt_match[0]

            low = load_rgb(low_path)
            gt  = load_rgb(gt_path)

            # resize GT
            gt = cv2.resize(gt, (low.shape[1], low.shape[0]))

            inp = to_tensor(low, self.device)

            h3, ref, sharp = self.pipeline.enhance(inp)

            # save
            base = os.path.splitext(name)[0]
            cv2.imwrite(f"{self.output_dir}/{base}_h3.png", cv2.cvtColor(h3, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f"{self.output_dir}/{base}_refined.png", cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f"{self.output_dir}/{base}_sharp.png", cv2.cvtColor(sharp, cv2.COLOR_RGB2BGR))

            # metrics
            results.append([
                name,
                PSNR(h3, gt), SSIM(h3, gt),
                PSNR(ref, gt), SSIM(ref, gt),
                PSNR(sharp, gt), SSIM(sharp, gt)
            ])

            print(f"[{idx}/{len(low_imgs)}] {name} done")

        df = pd.DataFrame(results, columns=[
            "file",
            "H3_PSNR", "H3_SSIM",
            "Refined_PSNR", "Refined_SSIM",
            "Sharp_PSNR", "Sharp_SSIM"
        ])

        csv_path = os.path.join(self.output_dir, "metrics.csv")
        df.to_csv(csv_path, index=False)

        print("\n Saved:", csv_path)
        print("\n Average metrics")
        print(df.mean(numeric_only=True))
