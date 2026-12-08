"""Automated 1080x1920 short-form gaming News & Controversy Reel generator."""

from __future__ import annotations

import asyncio
from io import BytesIO
import logging
from pathlib import Path
import subprocess
import tempfile

import edge_tts
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
import requests

from src.agent import PostPackage, ReelBeat
from src.config import BrandConfig, ReelConfig
from src.news_fetcher import DEFAULT_HEADERS
from src.renderer import (
    _BOLD_FONT_CANDIDATES,
    _REGULAR_FONT_CANDIDATES,
    _build_fallback_background,
    _draw_pill,
    _hex_to_rgb,
    _load_font,
    _paste_rounded_image,
    _wrap_text,
)

logger = logging.getLogger(__name__)

REEL_W = 1080
REEL_H = 1920


def _download_visual(image_url: str | None, referer_url: str | None = None) -> Image.Image | None:
    if not image_url:
        return None
    if "wikimedia.org" in image_url.lower():
        headers = {
            "User-Agent": "CardinalChaosAutoposter/1.0 (https://github.com)",
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
    else:
        headers = {
            **DEFAULT_HEADERS,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        }
        if referer_url:
            headers["Referer"] = referer_url
    try:
        resp = requests.get(image_url, headers=headers, timeout=15)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content))
        if img.width < 200 or img.height < 200:
            return None
        return img.convert("RGBA") if "A" in img.getbands() else img.convert("RGB")
    except Exception as exc:
        logger.debug("Could not download reel visual %s: %s", image_url, exc)
        return None


async def _synthesize_tts_async(text: str, out_path: Path, voice: str, rate: str) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_path))


def _synthesize_tts(text: str, out_path: Path, voice: str, rate: str) -> float:
    """Synthesize spoken MP3 via edge-tts and return its duration in seconds."""
    asyncio.run(_synthesize_tts_async(text, out_path, voice=voice, rate=rate))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return max(2.2, float(probe.stdout.strip()))


def _paste_visual_showcase(
    rgba_canvas: Image.Image,
    visual: Image.Image,
    box: tuple[int, int, int, int],
    bg_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
    radius: int = 28,
) -> None:
    """Render either opaque screenshots (fit) or transparent agent portraits (contain)."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0

    if visual.mode == "RGBA":
        alpha_extrema = visual.getchannel("A").getextrema()
        has_transparency = alpha_extrema[0] < 245
    else:
        has_transparency = False

    if has_transparency:
        backdrop = Image.new("RGBA", (w, h), (*bg_rgb, 255))
        glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow)
        gdraw.ellipse((w // 6, -h // 6, w - w // 6, h + h // 6), fill=(*accent_rgb, 110))
        glow = glow.filter(ImageFilter.GaussianBlur(70))
        backdrop = Image.alpha_composite(backdrop, glow)
        fitted = ImageOps.contain(visual, (w - 30, h - 20), method=Image.Resampling.LANCZOS)
        px = (w - fitted.width) // 2
        py = max(10, h - fitted.height)
        backdrop.alpha_composite(fitted, (px, py))

        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
        rgba_canvas.paste(backdrop, (x0, y0), mask)
    else:
        _paste_rounded_image(rgba_canvas, visual.convert("RGB"), box, radius=radius)


class ReelMaker:
    """Builds 1080x1920 vertical gaming news/controversy Reels with TTS voiceover."""

    def __init__(self, brand: BrandConfig, reel_config: ReelConfig):
        self.brand = brand
        self.reel_config = reel_config
        self.bg_rgb = _hex_to_rgb(brand.background_color)
        self.accent_rgb = _hex_to_rgb(brand.accent_color)
        self.secondary_rgb = _hex_to_rgb(brand.secondary_color)
        self.text_rgb = _hex_to_rgb(brand.text_color)
        self.muted_rgb = _hex_to_rgb(brand.muted_color)

    def _render_beat_frame(
        self,
        package: PostPackage,
        beat: ReelBeat,
        beat_idx: int,
        total_beats: int,
        beat_visual: Image.Image | None,
        hero_visual: Image.Image | None,
    ) -> Image.Image:
        bg_source = beat_visual or hero_visual
        if bg_source is not None:
            rgb_src = bg_source.convert("RGB")
            bg = ImageOps.fit(rgb_src, (REEL_W, REEL_H), method=Image.Resampling.LANCZOS)
            bg = bg.filter(ImageFilter.GaussianBlur(34))
            bg = ImageEnhance.Brightness(bg).enhance(0.24)
        else:
            bg = _build_fallback_background(self.bg_rgb, self.accent_rgb).resize(
                (REEL_W, REEL_H), Image.Resampling.LANCZOS
            )

        rgba = bg.convert("RGBA")
        wash = Image.new("RGBA", (REEL_W, REEL_H), (*self.bg_rgb, 175))
        rgba = Image.alpha_composite(rgba, wash)
        draw = ImageDraw.Draw(rgba, "RGBA")

        margin_x = 64
        pill_font = _load_font(_BOLD_FONT_CANDIDATES, 26)

        # Safe top header (y=155, clear of IG Reels top bar)
        _draw_pill(
            draw,
            (margin_x, 155),
            beat.highlight_tag.upper(),
            pill_font,
            fill=(*self.accent_rgb, 245),
            text_color=(255, 255, 255),
        )
        _draw_pill(
            draw,
            (REEL_W - margin_x, 155),
            self.brand.handle,
            pill_font,
            fill=(24, 29, 44, 230),
            text_color=self.text_rgb,
            align_right=True,
        )

        # Beat progress indicator bars
        bar_y = 238
        gap = 14
        bar_w = (REEL_W - margin_x * 2 - gap * (total_beats - 1)) // max(1, total_beats)
        for i in range(total_beats):
            bx0 = margin_x + i * (bar_w + gap)
            color = self.accent_rgb if i <= beat_idx else (255, 255, 255, 55)
            draw.rounded_rectangle((bx0, bar_y, bx0 + bar_w, bar_y + 8), radius=4, fill=color)

        # Center visual showcase
        showcase_box = (margin_x, 282, REEL_W - margin_x, 912)
        active_visual = beat_visual or hero_visual
        if active_visual is not None:
            _paste_visual_showcase(
                rgba,
                active_visual,
                showcase_box,
                bg_rgb=self.bg_rgb,
                accent_rgb=self.accent_rgb,
                radius=28,
            )
            draw = ImageDraw.Draw(rgba, "RGBA")
            draw.rounded_rectangle(showcase_box, radius=28, outline=(85, 98, 132, 220), width=3)
        else:
            draw.rounded_rectangle(
                showcase_box,
                radius=28,
                fill=(22, 27, 42, 235),
                outline=(70, 82, 114, 210),
                width=2,
            )

        # Hook / kinetic title block
        curr_y = 955
        draw.rounded_rectangle((margin_x, curr_y, margin_x + 110, curr_y + 8), radius=4, fill=self.accent_rgb)
        curr_y += 28

        title_font = _load_font(_BOLD_FONT_CANDIDATES, 58)
        title_lines = _wrap_text(draw, beat.on_screen_title.upper(), title_font, REEL_W - margin_x * 2)[:2]
        for line in title_lines:
            bbox = draw.textbbox((0, 0), line, font=title_font)
            draw.text((margin_x, curr_y - bbox[1]), line, font=title_font, fill=self.text_rgb)
            curr_y += (bbox[3] - bbox[1]) + 14

        curr_y += 20

        # Readable narration caption box (kept above bottom Reels UI safe zone y=1500)
        cap_font = _load_font(_REGULAR_FONT_CANDIDATES, 35)
        cap_inner_w = REEL_W - margin_x * 2 - 56
        cap_lines = _wrap_text(draw, beat.narration, cap_font, cap_inner_w)[:4]
        line_h = 46
        box_h = max(130, len(cap_lines) * line_h + 44)
        cap_box = (margin_x, curr_y, REEL_W - margin_x, min(1450, curr_y + box_h))
        draw.rounded_rectangle(
            cap_box,
            radius=24,
            fill=(18, 22, 34, 238),
            outline=(58, 70, 98, 220),
            width=2,
        )

        text_y = curr_y + 24
        for line in cap_lines:
            bbox = draw.textbbox((0, 0), line, font=cap_font)
            draw.text((margin_x + 28, text_y - bbox[1]), line, font=cap_font, fill=(232, 238, 248))
            text_y += line_h

        # Subtle source / CTA strip safely above IG caption overlay
        strip_y = 1488
        strip_font = _load_font(_BOLD_FONT_CANDIDATES, 22)
        draw.text(
            (margin_x, strip_y),
            f"SOURCE: {package.article.source.upper()}",
            font=strip_font,
            fill=self.muted_rgb,
        )
        return rgba.convert("RGB")

    def render_reel(self, package: PostPackage, output_dir: Path) -> Path:
        """Synthesize narration, animate beat scenes, and export 1080x1920 MP4 Reel."""
        if not package.reel_beats:
            raise ValueError("Cannot render Reel: PostPackage has no reel_beats.")

        output_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = output_dir / "reel.mp4"
        hero_visual = _download_visual(package.article.image_url, referer_url=package.article.url)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            segment_paths: list[Path] = []
            fps = self.reel_config.fps
            total_beats = len(package.reel_beats)

            for idx, beat in enumerate(package.reel_beats):
                audio_path = tmp_dir / f"beat_{idx:02d}.mp3"
                speech_dur = _synthesize_tts(
                    beat.narration,
                    audio_path,
                    voice=self.reel_config.voice,
                    rate=self.reel_config.voice_rate,
                )
                clip_dur = speech_dur + 0.28

                beat_visual = _download_visual(beat.image_url, referer_url=package.article.url)
                frame_img = self._render_beat_frame(
                    package=package,
                    beat=beat,
                    beat_idx=idx,
                    total_beats=total_beats,
                    beat_visual=beat_visual,
                    hero_visual=hero_visual,
                )
                frame_path = tmp_dir / f"frame_{idx:02d}.png"
                frame_img.save(frame_path, format="PNG")

                # Save cover frame for preview inspection
                if idx == 0:
                    frame_img.save(output_dir / "cover_preview.jpg", format="JPEG", quality=92)

                seg_path = tmp_dir / f"seg_{idx:02d}.mp4"
                n_frames = max(30, int(round(clip_dur * fps)))
                zoom_expr = f"1+0.05*(on/{n_frames})"
                vf = (
                    f"scale=1620:2880,zoompan=z='{zoom_expr}':"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={n_frames}:s={REEL_W}x{REEL_H}:fps={fps},format=yuv420p"
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(frame_path),
                        "-i",
                        str(audio_path),
                        "-filter_complex",
                        f"[0:v]{vf}[v];[1:a]apad=pad_dur=0.28,atrim=0:{clip_dur:.3f}[a]",
                        "-map",
                        "[v]",
                        "-map",
                        "[a]",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "20",
                        "-c:a",
                        "aac",
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        "-b:a",
                        "192k",
                        "-t",
                        f"{clip_dur:.3f}",
                        str(seg_path),
                    ],
                    check=True,
                    capture_output=True,
                )
                segment_paths.append(seg_path)

            concat_list = tmp_dir / "concat.txt"
            concat_list.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p in segment_paths),
                encoding="utf-8",
            )

            bg_tracks = sorted(Path("assets/audio").glob("*.mp3")) if Path("assets/audio").exists() else []
            if bg_tracks:
                vol = self.reel_config.background_music_volume
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_list),
                        "-stream_loop",
                        "-1",
                        "-i",
                        str(bg_tracks[0]),
                        "-filter_complex",
                        f"[1:a]volume={vol}[bg];[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                        "-map",
                        "0:v",
                        "-map",
                        "[aout]",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-movflags",
                        "+faststart",
                        str(out_mp4),
                    ],
                    check=True,
                    capture_output=True,
                )
            else:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(concat_list),
                        "-c:v",
                        "copy",
                        "-c:a",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(out_mp4),
                    ],
                    check=True,
                    capture_output=True,
                )

        logger.info("Rendered Reel MP4 to %s", out_mp4)
        return out_mp4
