"""Image verification harness comparing rendered PNG/HDR output against 1998 reference screenshots."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load_radiance_hdr(path: str) -> np.ndarray:
    """Pure-NumPy Radiance RGBE (.hdr / .pic) loader returning linear float32 (H, W, 3)."""
    with open(path, "rb") as f:
        exposure = 1.0
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF in HDR header: {path}")
            s = line.decode("ascii", errors="ignore").strip()
            if s == "":
                break
            if s.startswith("EXPOSURE="):
                exposure *= float(s.split("=", 1)[1].strip())
        res_line = f.readline().decode("ascii", errors="ignore").strip().split()
        if len(res_line) != 4:
            raise ValueError(f"Invalid HDR resolution line: {res_line}")
        h, w = int(res_line[1]), int(res_line[3])
        rgbe = np.zeros((h, w, 4), dtype=np.uint8)
        for y in range(h):
            hdr4 = f.read(4)
            if len(hdr4) < 4:
                raise ValueError(f"Truncated HDR scanline {y}: {path}")
            if hdr4[0] == 2 and hdr4[1] == 2 and (hdr4[2] & 0x80) == 0 and ((hdr4[2] << 8) | hdr4[3]) == w:
                for ch in range(4):
                    x = 0
                    while x < w:
                        code = f.read(1)
                        if not code:
                            raise ValueError(f"Truncated HDR RLE scanline {y}")
                        c = code[0]
                        if c > 128:
                            cnt = c - 128
                            val = f.read(1)[0]
                            rgbe[y, x:x + cnt, ch] = val
                            x += cnt
                        else:
                            raw = np.frombuffer(f.read(c), dtype=np.uint8)
                            rgbe[y, x:x + c, ch] = raw
                            x += c
            else:
                rest = f.read((w - 1) * 4)
                row = np.frombuffer(hdr4 + rest, dtype=np.uint8).reshape(w, 4)
                rgbe[y] = row
    e = rgbe[..., 3].astype(np.int32)
    scale = np.where(e > 0, np.ldexp(1.0, e - 136) / exposure, 0.0).astype(np.float32)
    rgb = (rgbe[..., :3].astype(np.float32) + 0.5) * scale[..., None]
    return np.where(e[..., None] > 0, rgb, 0.0).astype(np.float32)


def load_image_display(path: str) -> np.ndarray:
    ext = Path(path).suffix.lower()
    if ext in (".hdr", ".pic"):
        lin = np.clip(load_radiance_hdr(path), 0.0, 1.0)
        return np.power(lin, 1.0 / 2.2, dtype=np.float32)
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def crop_reference_4dwm(img: np.ndarray) -> np.ndarray:
    """Crops 652x505 IRIX 4Dwm capture (e.g., step7.jpg / step8e.jpg) to exact 640x480 payload."""
    if img.shape[0] == 505 and img.shape[1] == 652:
        return img[19:499, 6:646]
    return img


def compute_metrics(render_path: str, ref_path: str) -> dict:
    rend = load_image_display(render_path)
    ref_raw = load_image_display(ref_path)
    ref = crop_reference_4dwm(ref_raw)
    if rend.shape != ref.shape:
        raise ValueError(f"Shape mismatch: render={rend.shape} vs cropped ref={ref.shape}")
    psnr = float(peak_signal_noise_ratio(ref, rend, data_range=1.0))
    ssim = float(structural_similarity(ref, rend, channel_axis=2, data_range=1.0))
    mae = float(np.mean(np.abs(ref - rend)))
    return {"psnr_db": psnr, "ssim": ssim, "mae": mae, "shape": list(rend.shape)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", required=True, help="Rendered sRGB PNG or Radiance HDR image path")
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
