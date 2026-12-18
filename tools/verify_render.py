"""Image verification harness comparing rendered PNG/HDR output against 1998 reference screenshots."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def crop_reference_4dwm(img: np.ndarray) -> np.ndarray:
    """Crops 652x505 IRIX 4Dwm capture (e.g., step7.jpg / step8e.jpg) to exact 640x480 payload."""
    if img.shape[0] == 505 and img.shape[1] == 652:
        return img[19:499, 6:646]
    return img


def compute_metrics(render_path: str, ref_path: str) -> dict:
    rend = np.asarray(Image.open(render_path).convert("RGB"), dtype=np.float32) / 255.0
    ref_raw = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float32) / 255.0
    ref = crop_reference_4dwm(ref_raw)
    if rend.shape != ref.shape:
        raise ValueError(f"Shape mismatch: render={rend.shape} vs cropped ref={ref.shape}")
    psnr = float(peak_signal_noise_ratio(ref, rend, data_range=1.0))
    ssim = float(structural_similarity(ref, rend, channel_axis=2, data_range=1.0))
    mae = float(np.mean(np.abs(ref - rend)))
    return {"psnr_db": psnr, "ssim": ssim, "mae": mae, "shape": list(rend.shape)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", required=True, help="Rendered sRGB image path")
    ap.add_argument("--reference", required=True, help="Reference image path (e.g. step7.jpg / step8e.jpg)")
    ap.add_argument("--min-psnr", type=float, default=28.0)
    ap.add_argument("--min-ssim", type=float, default=0.93)
    args = ap.parse_args()

    res = compute_metrics(args.render, args.reference)
    print(f"PSNR={res['psnr_db']:.2f} dB, SSIM={res['ssim']:.4f}, MAE={res['mae']:.4f}, shape={res['shape']}")
    ok = res["psnr_db"] >= args.min_psnr and res["ssim"] >= args.min_ssim
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
