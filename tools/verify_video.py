"""Verification harness for Queue 4 10-bit AV1 HDR10 encoded video output."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio


def probe_video(video_path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        video_path,
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def verify_full_decode(video_path: str) -> int:
    res = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", video_path, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    if res.returncode != 0 or res.stderr.strip():
        print(f"FAIL decode stderr: {res.stderr}", file=sys.stderr)
        return 1
    return 0


def parse_int_safe(val) -> int:
    if val is None:
        return 0
    s = str(val).strip()
    return int(s) if s.isdigit() else 0


def check_roundtrip_psnr(video_path: str, ref_frame_path: str, frame_index: int = 0) -> float:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_png = str(Path(tmp_dir) / "decoded_check.png")
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", video_path,
            "-vf", f"select=eq(n\\,{frame_index}),zscale=t=linear:npl=203,zscale=p=bt709:t=iec61966-2-1:m=bt709,format=rgb24",
            "-fps_mode", "vfr", "-vframes", "1",
            tmp_png,
        ]
        subprocess.run(cmd, check=True)
        dec = np.asarray(Image.open(tmp_png).convert("RGB"), dtype=np.float32) / 255.0
    ref = np.asarray(Image.open(ref_frame_path).convert("RGB"), dtype=np.float32) / 255.0
    if dec.shape != ref.shape:
        raise ValueError(f"Decoded shape {dec.shape} != ref shape {ref.shape}")
    return float(peak_signal_noise_ratio(ref, dec, data_range=1.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Encoded AV1 HDR10 video (.mkv / .mp4)")
    ap.add_argument("--min-frames", type=int, default=1)
    ap.add_argument("--ref-srgb-frame", help="Optional SDR/BT709 frame 0 reference for PSNR >= 42 check")
    args = ap.parse_args()

    meta = probe_video(args.video)
    streams = meta.get("streams", [])
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    if not vstreams:
        print("FAIL: No video stream found", file=sys.stderr)
        return 1
    vs = vstreams[0]
    codec = vs.get("codec_name")
    pix_fmt = vs.get("pix_fmt")
    c_pri = vs.get("color_primaries")
    c_trc = vs.get("color_transfer")
    c_spc = vs.get("color_space")
    c_rng = vs.get("color_range")
    side_types = {str(sd.get("side_data_type", "")).lower() for sd in vs.get("side_data_list", [])}
    has_mdm = any("mastering display" in t for t in side_types)
    has_cll = any("content light level" in t for t in side_types)

    nb_frames = parse_int_safe(vs.get("nb_frames"))
    if nb_frames == 0:
        out2 = subprocess.check_output([
            "ffprobe", "-v", "quiet", "-count_packets", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_packets", "-print_format", "json", args.video
        ], text=True)
        nb_frames = parse_int_safe(json.loads(out2)["streams"][0].get("nb_read_packets"))

    print(
        f"AV1 Stream: codec={codec}, pix_fmt={pix_fmt}, {vs.get('width')}x{vs.get('height')}, "
        f"primaries={c_pri}, trc={c_trc}, space={c_spc}, range={c_rng}, "
        f"mdm={has_mdm}, cll={has_cll}, frames={nb_frames}"
    )

    ok = (
        codec == "av1"
        and pix_fmt == "yuv420p10le"
        and c_pri == "bt2020"
        and c_trc == "smpte2084"
        and c_spc == "bt2020nc"
        and c_rng == "tv"
        and has_mdm
        and has_cll
        and nb_frames >= args.min_frames
    )
    if not ok:
        print("FAIL: HDR10 stream metadata or frame count check failed", file=sys.stderr)
        return 2
    if verify_full_decode(args.video) != 0:
        return 3
    if args.ref_srgb_frame:
        p = check_roundtrip_psnr(args.video, args.ref_srgb_frame, 0)
        print(f"Round-trip AV1 frame 0 PSNR vs source: {p:.2f} dB")
        if p < 42.0:
            return 4
    print("AV1 HDR10 full stream decode + metadata check PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
