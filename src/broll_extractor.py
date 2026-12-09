"""Extract caption-free, centered 1080x960 gameplay B-roll clips from raw or letterboxed videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image


def probe_video_dimensions(video_path: Path) -> tuple[int, int, float]:
    """Return (width, height, duration_sec) for a video file."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    return int(stream.get("width", 1920)), int(stream.get("height", 1080)), float(fmt.get("duration", 0.0))


def detect_vertical_gameplay_bounds(img: Image.Image) -> tuple[int, int] | None:
    """Find (y_top, y_bottom) of non-black gameplay inside a vertical letterboxed video."""
    gray = img.convert("L")
    w, h = gray.size
    if h <= w:
        return None
    pixels = gray.load()
    active_rows: list[int] = []
    # Sample middle horizontal band (avoids edge noise, detects solid dark letterbox vs gameplay)
    x0, x1 = int(w * 0.15), int(w * 0.85)
    for y in range(h):
        row_vals = [pixels[x, y] for x in range(x0, x1, 6)]
        avg = sum(row_vals) / max(1, len(row_vals))
        # Caption text on black bar has low average brightness; gameplay has mid-tone scene pixels
        non_black = sum(1 for v in row_vals if v > 26)
        if avg > 24 and (non_black / max(1, len(row_vals))) > 0.65:
            active_rows.append(y)

    if len(active_rows) < int(h * 0.25):
        return None
    # Find largest contiguous vertical block of active gameplay rows
    best_start, best_end = active_rows[0], active_rows[0]
    cur_start, cur_end = active_rows[0], active_rows[0]
    for y in active_rows[1:]:
        if y - cur_end <= 12:
            cur_end = y
        else:
            if (cur_end - cur_start) > (best_end - best_start):
                best_start, best_end = cur_start, cur_end
            cur_start, cur_end = y, y
    if (cur_end - cur_start) > (best_end - best_start):
        best_start, best_end = cur_start, cur_end

    # Trim 14px safety margin from top/bottom edges of gameplay box
    return max(0, best_start + 14), min(h, best_end - 14)


def build_auto_crop_expr(video_path: Path) -> str:
    """Choose a centered 1080x960 ffmpeg crop filter matching landscape or letterboxed vertical video."""
    w, h, dur = probe_video_dimensions(video_path)
    if h <= w:
        return "scale=1920:1080,crop=1080:960:420:60,fps=30"

    sample_t = min(2.0, max(0.2, dur * 0.2))
    with tempfile.TemporaryDirectory() as tmp:
        sample_jpg = Path(tmp) / "sample.jpg"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{sample_t:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(sample_jpg),
                "-loglevel",
                "error",
            ],
            check=True,
        )
        bounds = detect_vertical_gameplay_bounds(Image.open(sample_jpg))

    if bounds:
        y_top, y_bot = bounds
        box_h = y_bot - y_top
        if box_h >= int(w * 0.6):
            # Scale width to 1080, then center-crop 960px tall inside the clean gameplay region
            scaled_top = int(round(y_top * (1080.0 / w)))
            scaled_bot = int(round(y_bot * (1080.0 / w)))
            scaled_box_h = scaled_bot - scaled_top
            if scaled_box_h >= 960:
                crop_y = scaled_top + (scaled_box_h - 960) // 2
                return f"scale=1080:-2,crop=1080:960:0:{crop_y},fps=30"
            # Slightly zoom gameplay box cleanly to fill 1080x960 without touching black caption bars
            return (
                f"crop={w}:{box_h}:0:{y_top},"
                f"scale=1080:960:force_original_aspect_ratio=increase,"
                f"crop=1080:960,fps=30"
            )

    return "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:960:0:480,fps=30"


def frame_has_caption_bar(img: Image.Image) -> bool:
    """Detect CapCut-style dark horizontal caption banners in the center/lower gameplay zone."""
    gray = img.convert("L")
    w, h = gray.size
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
        if (dark_count / samples) > 0.35 and (bright_count / samples) > 0.03:
            dark_text_rows += 1

    return dark_text_rows >= 4


def find_clean_segments(
    video_path: Path,
    clip_len: float = 7.0,
    sample_step: float = 1.0,
    max_clips: int = 8,
    crop_expr: str | None = None,
) -> list[tuple[float, float]]:
    """Sample frames across video_path (after optional crop) and return caption-free (start, end) ranges."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        vf = f"{crop_expr},fps={1.0 / sample_step:.4f},scale=480:-1" if crop_expr else f"fps={1.0 / sample_step:.4f},scale=480:-1"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vf",
                vf,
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
            idx += min_clean_frames + 2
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
    crop_expr: str | None = None,
) -> list[Path]:
    """Extract caption-free 1080x960 B-roll MP4 clips from a raw or letterboxed gameplay video."""
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_crop = crop_expr or build_auto_crop_expr(video_path)
    segments = find_clean_segments(
        video_path,
        clip_len=clip_len,
        max_clips=max_clips,
        crop_expr=effective_crop,
    )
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
                effective_crop,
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


def sync_raw_gameplay_folder(
    source_dir: Path,
    output_dir: Path,
    clip_len: float = 7.0,
    max_clips_per_video: int = 6,
) -> list[Path]:
    """Process all unprocessed MP4/MOV/MKV recordings in source_dir into assets/broll/."""
    source_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = source_dir / ".processed.json"
    processed: set[str] = set()
    if manifest_path.exists():
        processed = set(json.loads(manifest_path.read_text(encoding="utf-8")).get("files", []))

    all_saved: list[Path] = []
    video_exts = {".mp4", ".mov", ".mkv", ".webm"}
    candidates = sorted(
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in video_exts and p.name not in processed
    )
    for vid in candidates:
        clips = extract_broll_clips(
            vid,
            output_dir,
            clip_len=clip_len,
            max_clips=max_clips_per_video,
        )
        all_saved.extend(clips)
        processed.add(vid.name)

    manifest_path.write_text(json.dumps({"files": sorted(processed)}, indent=2), encoding="utf-8")
    return all_saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract caption-free Valorant B-roll clips.")
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=None,
        help="Optional video file or folder (omit to sync assets/raw_gameplay/)",
    )
    parser.add_argument("--out", type=Path, default=Path("assets/broll"))
    parser.add_argument("--raw-dir", type=Path, default=Path("assets/raw_gameplay"))
    parser.add_argument("--clip-len", type=float, default=7.0)
    parser.add_argument("--max-clips", type=int, default=6)
    parser.add_argument(
        "--crop",
        default=None,
        help="Optional custom ffmpeg filter (auto-detected for landscape/vertical if omitted)",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Automatically git add, commit, and push extracted clips in assets/broll/",
    )
    args = parser.parse_args()

    if args.video is None:
        clips = sync_raw_gameplay_folder(
            args.raw_dir,
            args.out,
            clip_len=args.clip_len,
            max_clips_per_video=args.max_clips,
        )
    elif args.video.is_dir():
        clips = sync_raw_gameplay_folder(
            args.video,
            args.out,
            clip_len=args.clip_len,
            max_clips_per_video=args.max_clips,
        )
    else:
        clips = extract_broll_clips(
            args.video,
            args.out,
            clip_len=args.clip_len,
            max_clips=args.max_clips,
            crop_expr=args.crop,
        )

    print(f"Extracted {len(clips)} caption-free B-roll clip(s) into {args.out}")
    if args.push and clips:
        subprocess.run(["git", "add", str(args.out)], check=True)
        subprocess.run(
            ["git", "commit", "-m", f"chore: add {len(clips)} Valorant gameplay B-roll clips"],
            check=True,
        )
        subprocess.run(["git", "pull", "--rebase"], check=True)
        subprocess.run(["git", "push"], check=True)
        print("Committed and pushed new B-roll clips to GitHub.")


if __name__ == "__main__":
    main()
