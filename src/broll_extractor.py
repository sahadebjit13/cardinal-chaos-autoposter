"""Utility to extract caption-free 1080x960 gameplay B-roll clips from source videos."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image


def frame_has_caption_bar(img: Image.Image) -> bool:
    """Detect CapCut-style dark horizontal caption banners in the center/lower gameplay zone."""
    gray = img.convert("L")
    w, h = gray.size
    # Inspect central-lower horizontal bands where CapCut subtitle boxes typically appear
    y_start = int(h * 0.42)
    y_end = int(h * 0.82)
    x_start = int(w * 0.18)
    x_end = int(w * 0.82)
    band_w = x_end - x_start
    if band_w <= 0:
        return False

    pixels = gray.load()
    dark_text_rows = 0
    for y in range(y_start, y_end, 2):
        dark_count = 0
        bright_count = 0
        for x in range(x_start, x_end, 3):
            val = pixels[x, y]
            if val < 28:
                dark_count += 1
            elif val > 225:
                bright_count += 1
        samples = max(1, band_w // 3)
        # A CapCut black box behind white text has high near-black density + crisp white text pixels
        if (dark_count / samples) > 0.35 and (bright_count / samples) > 0.03:
            dark_text_rows += 1

    return dark_text_rows >= 4


def find_clean_segments(
    video_path: Path,
    clip_len: float = 7.0,
    sample_step: float = 1.0,
    max_clips: int = 8,
) -> list[tuple[float, float]]:
    """Sample frames across video_path and return (start, end) ranges free of captions."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"fps={1.0 / sample_step:.4f},scale=480:-1",
                str(tmp_dir / "s_%05d.jpg"),
                "-loglevel",
                "error",
            ],
            check=True,
        )
        frames = sorted(tmp_dir.glob("s_*.jpg"))
        clean_flags = [not frame_has_caption_bar(Image.open(f)) for f in frames]

    min_clean_frames = max(2, int(clip_len / sample_step))
    segments: list[tuple[float, float]] = []
    idx = 0
    while idx + min_clean_frames <= len(clean_flags) and len(segments) < max_clips:
        window = clean_flags[idx : idx + min_clean_frames]
        if all(window):
            start_sec = idx * sample_step
            segments.append((start_sec, start_sec + clip_len))
            idx += min_clean_frames + 2  # skip slightly between clips for variety
        else:
            idx += 1
    return segments


def _next_broll_index(output_dir: Path) -> int:
    highest = 0
    for path in output_dir.glob("broll_*.mp4"):
        m = re.search(r"broll_(\d+)$", path.stem)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def extract_broll_clips(
    video_path: Path,
    output_dir: Path,
    clip_len: float = 7.0,
    max_clips: int = 8,
    crop_expr: str = "scale=1920:1080,crop=1080:960:420:60,fps=30",
) -> list[Path]:
    """Extract caption-free 1080x960 B-roll MP4 clips from a source gameplay video."""
    output_dir.mkdir(parents=True, exist_ok=True)
    segments = find_clean_segments(video_path, clip_len=clip_len, max_clips=max_clips)
    start_idx = _next_broll_index(output_dir)
    saved: list[Path] = []
    for offset, (start_t, end_t) in enumerate(segments):
        out_path = output_dir / f"broll_{start_idx + offset:02d}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{start_t:.2f}",
                "-t",
                f"{end_t - start_t:.2f}",
                "-i",
                str(video_path),
                "-vf",
                crop_expr,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            check=True,
            capture_output=True,
        )
        saved.append(out_path)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract caption-free Valorant B-roll clips.")
    parser.add_argument("video", type=Path, help="Source gameplay video path")
    parser.add_argument("--out", type=Path, default=Path("assets/broll"))
    parser.add_argument("--clip-len", type=float, default=7.0)
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument(
        "--crop",
        default="scale=1920:1080,crop=1080:960:420:60,fps=30",
        help="FFmpeg video filter (use to crop out top/bottom caption bars if needed)",
    )
    args = parser.parse_args()
    clips = extract_broll_clips(
        args.video,
        args.out,
        clip_len=args.clip_len,
        max_clips=args.max_clips,
        crop_expr=args.crop,
    )
    print(f"Extracted {len(clips)} caption-free B-roll clip(s) to {args.out}")


if __name__ == "__main__":
    main()
