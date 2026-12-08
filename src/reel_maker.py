"""Automated 1080x1920 full-canvas gaming Reels generator with B-roll, synced captions, and Gemini TTS."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import logging
import os
from pathlib import Path
import random
import subprocess
import tempfile

import edge_tts
from google import genai
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
import requests

from src.agent import PostPackage, ReelBeat
from src.config import BrandConfig, ReelConfig
from src.news_fetcher import DEFAULT_HEADERS
from src.renderer import (
    _BOLD_FONT_CANDIDATES,
    _build_fallback_background,
    _draw_pill,
    _hex_to_rgb,
    _load_font,
    _wrap_text,
)

logger = logging.getLogger(__name__)

REEL_W = 1080
REEL_H = 1920
HALF_H = 960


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


def _probe_duration(media_path: Path) -> float:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return max(1.8, float(probe.stdout.strip()))


async def _synthesize_edge_tts_async(text: str, out_path: Path, voice: str, rate: str) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_path))


def _synthesize_gemini_tts(text: str, out_wav: Path, reel_config: ReelConfig) -> bool:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return False

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    for model_name in ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"):
        try:
            interaction = client.interactions.create(
                model=model_name,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": text,
                                "annotations": [
                                    {
                                        "type": "speech_metadata",
                                        "style": reel_config.gemini_tts_style,
                                    }
                                ],
                            }
                        ],
                    }
                ],
                response_format={"type": "audio"},
                generation_config={"speech_config": [{"voice": reel_config.gemini_voice}]},
            )
            audio = getattr(interaction, "output_audio", None)
            if audio and getattr(audio, "data", None):
                raw_bytes = (
                    base64.b64decode(audio.data)
                    if isinstance(audio.data, str)
                    else bytes(audio.data)
                )
                out_wav.write_bytes(raw_bytes)
                return True
        except Exception as exc:
            logger.warning("Gemini TTS (%s) failed: %s", model_name, exc)
    return False


def _synthesize_tts(text: str, out_audio: Path, reel_config: ReelConfig) -> float:
    """Synthesize expressive narration audio (Gemini 3.8 TTS primary, edge-tts fallback)."""
    raw_wav = out_audio.with_suffix(".raw.wav")
    used_gemini = False
    if reel_config.tts_provider == "gemini":
        used_gemini = _synthesize_gemini_tts(text, raw_wav, reel_config)

    if used_gemini and raw_wav.exists():
        # Trim dead leading/trailing silence so cuts feel tight and punchy
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_wav),
                "-af",
                "silenceremove=start_periods=1:start_threshold=-42dB,areverse,silenceremove=start_periods=1:start_threshold=-42dB,areverse",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(out_audio),
            ],
            check=True,
            capture_output=True,
        )
        raw_wav.unlink(missing_ok=True)
    else:
        mp3_tmp = out_audio.with_suffix(".edge.mp3")
        asyncio.run(
            _synthesize_edge_tts_async(
                text,
                mp3_tmp,
                voice=reel_config.voice,
                rate=reel_config.voice_rate,
            )
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_tmp), "-c:a", "aac", "-b:a", "192k", str(out_audio)],
            check=True,
            capture_output=True,
        )
        mp3_tmp.unlink(missing_ok=True)

    return _probe_duration(out_audio)


def _format_ass_time(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    hrs = cs_total // 360000
    mins = (cs_total % 360000) // 6000
    secs = (cs_total % 6000) // 100
    cs = cs_total % 100
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def build_synced_ass_subtitles(
    beats_with_timings: list[tuple[ReelBeat, float, float]],
    accent_hex: str = "#FF3B5C",
) -> str:
    """Build CapCut-style 2-4 word chunked ASS subtitles synced across each beat window."""
    # ASS colors are &HAABBGGRR
    clean_hex = accent_hex.strip().lstrip("#")
    if len(clean_hex) == 6:
        r, g, b = clean_hex[0:2], clean_hex[2:4], clean_hex[4:6]
        accent_ass = f"&H00{b}{g}{r}"
    else:
        accent_ass = "&H005C3BFF"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {REEL_W}
PlayResY: {REEL_H}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CapCut,DejaVu Sans,64,&H00FFFFFF,{accent_ass},&H00080A10,&H80000000,-1,0,0,0,100,100,1,0,1,7,3,2,70,70,730,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for beat, start_t, end_t in beats_with_timings:
        words = beat.narration.strip().split()
        if not words:
            continue
        chunks: list[str] = []
        i = 0
        while i < len(words):
            chunk_words = words[i : i + 3]
            if len(words) - (i + 3) == 1:
                chunk_words = words[i : i + 4]
                i += 4
            else:
                i += 3
            chunks.append(" ".join(chunk_words))

        span = max(0.5, (end_t - start_t) - 0.12)
        weights = [max(3, len(c)) for c in chunks]
        total_w = sum(weights)
        cursor = start_t
        for idx, chunk in enumerate(chunks):
            dur = span * (weights[idx] / total_w)
            t0 = _format_ass_time(cursor)
            t1 = _format_ass_time(cursor + dur)
            cursor += dur
            safe_txt = chunk.upper().replace("{", "(").replace("}", ")")
            # Subtle pop-in animation tag
            events.append(
                f"Dialogue: 0,{t0},{t1},CapCut,,0,0,0,,{{\\fscx92\\fscy92\\t(0,80,\\fscx100\\fscy100)}}{safe_txt}"
            )

    return header + "\n".join(events) + "\n"


def _apply_top_and_bottom_scrims(img: Image.Image, bg_rgb: tuple[int, int, int]) -> Image.Image:
    w, h = img.size
    grad = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grad)
    for y in range(250):
        alpha = int(195 * (1.0 - y / 250.0))
        draw.line([(0, y), (w, y)], fill=(*bg_rgb, alpha))
    start_y = h - 380
    span = h - start_y
    for y in range(start_y, h):
        p = (y - start_y) / span
        alpha = int(248 * min(1.0, (p ** 1.35) * 1.08))
        draw.line([(0, y), (w, y)], fill=(*bg_rgb, alpha))
    return Image.alpha_composite(img.convert("RGBA"), grad)


class ReelMaker:
    """Builds 1080x1920 split-screen gaming Reels with B-roll, dynamic captions, and Gemini TTS."""

    def __init__(self, brand: BrandConfig, reel_config: ReelConfig):
        self.brand = brand
        self.reel_config = reel_config
        self.bg_rgb = _hex_to_rgb(brand.background_color)
        self.accent_rgb = _hex_to_rgb(brand.accent_color)
        self.secondary_rgb = _hex_to_rgb(brand.secondary_color)
        self.text_rgb = _hex_to_rgb(brand.text_color)
        self.muted_rgb = _hex_to_rgb(brand.muted_color)

    def _render_top_panel(
        self,
        package: PostPackage,
        beat: ReelBeat,
        beat_idx: int,
        total_beats: int,
        beat_visual: Image.Image | None,
        hero_visual: Image.Image | None,
    ) -> Image.Image:
        """Render the 1080x960 full-bleed top story visual + hook title."""
        visual = beat_visual or hero_visual
        if visual is not None:
            has_alpha = (
                visual.mode == "RGBA" and visual.getchannel("A").getextrema()[0] < 245
            )
            if has_alpha:
                base = _build_fallback_background(self.bg_rgb, self.accent_rgb).resize(
                    (REEL_W, HALF_H), Image.Resampling.LANCZOS
                )
                rgba_base = base.convert("RGBA")
                fitted = ImageOps.contain(visual, (REEL_W - 80, HALF_H - 90), method=Image.Resampling.LANCZOS)
                px = (REEL_W - fitted.width) // 2
                py = max(70, HALF_H - fitted.height)
                rgba_base.alpha_composite(fitted, (px, py))
                canvas = rgba_base.convert("RGB")
            else:
                canvas = ImageOps.fit(
                    visual.convert("RGB"), (REEL_W, HALF_H), method=Image.Resampling.LANCZOS
                )
                canvas = ImageEnhance.Contrast(canvas).enhance(1.06)
        else:
            canvas = _build_fallback_background(self.bg_rgb, self.accent_rgb).resize(
                (REEL_W, HALF_H), Image.Resampling.LANCZOS
            )

        rgba = _apply_top_and_bottom_scrims(canvas, self.bg_rgb)
        draw = ImageDraw.Draw(rgba, "RGBA")

        margin_x = 56
        pill_font = _load_font(_BOLD_FONT_CANDIDATES, 25)
        _draw_pill(
            draw,
            (margin_x, 112),
            beat.highlight_tag.upper(),
            pill_font,
            fill=(*self.accent_rgb, 245),
            text_color=(255, 255, 255),
        )
        _draw_pill(
            draw,
            (REEL_W - margin_x, 112),
            self.brand.handle,
            pill_font,
            fill=(18, 22, 34, 220),
            text_color=self.text_rgb,
            align_right=True,
        )

        # Progress bar segments
        bar_y = 192
        gap = 12
        bar_w = (REEL_W - margin_x * 2 - gap * (total_beats - 1)) // max(1, total_beats)
        for i in range(total_beats):
            bx0 = margin_x + i * (bar_w + gap)
            color = self.accent_rgb if i <= beat_idx else (255, 255, 255, 70)
            draw.rounded_rectangle((bx0, bar_y, bx0 + bar_w, bar_y + 7), radius=4, fill=color)

        # Kinetic hook title anchored cleanly at bottom of top panel (above y=960 seam)
        title_font = _load_font(_BOLD_FONT_CANDIDATES, 56)
        title_lines = _wrap_text(draw, beat.on_screen_title.upper(), title_font, REEL_W - margin_x * 2)[:2]
        line_heights = []
        for line in title_lines:
            bbox = draw.textbbox((0, 0), line, font=title_font)
            line_heights.append(bbox[3] - bbox[1])
        total_h = sum(line_heights) + max(0, len(title_lines) - 1) * 12
        curr_y = HALF_H - 36 - total_h

        draw.rounded_rectangle(
            (margin_x, curr_y - 24, margin_x + 100, curr_y - 16),
            radius=4,
            fill=self.accent_rgb,
        )
        for line in title_lines:
            bbox = draw.textbbox((0, 0), line, font=title_font)
            draw.text((margin_x + 2, curr_y - bbox[1] + 3), line, font=title_font, fill=(0, 0, 0, 190))
            draw.text((margin_x, curr_y - bbox[1]), line, font=title_font, fill=self.text_rgb)
            curr_y += (bbox[3] - bbox[1]) + 12

        return rgba.convert("RGB")

    def _render_beat_frame(
        self,
        package: PostPackage,
        beat: ReelBeat,
        beat_idx: int,
        total_beats: int,
        beat_visual: Image.Image | None,
        hero_visual: Image.Image | None,
        bottom_visual: Image.Image | None = None,
    ) -> Image.Image:
        """Compose a full 1080x1920 preview frame (top story panel + bottom gameplay/visual)."""
        top_img = self._render_top_panel(package, beat, beat_idx, total_beats, beat_visual, hero_visual)
        if bottom_visual is not None:
            bot_img = ImageOps.fit(bottom_visual.convert("RGB"), (REEL_W, HALF_H), method=Image.Resampling.LANCZOS)
        else:
            bot_img = _build_fallback_background(self.bg_rgb, self.secondary_rgb).resize(
                (REEL_W, HALF_H), Image.Resampling.LANCZOS
            )

        full = Image.new("RGB", (REEL_W, REEL_H))
        full.paste(top_img, (0, 0))
        full.paste(bot_img, (0, HALF_H))
        draw = ImageDraw.Draw(full)
        draw.rectangle((0, HALF_H - 2, REEL_W, HALF_H + 2), fill=self.accent_rgb)
        return full

    @staticmethod
    def _discover_broll_clips() -> list[Path]:
        broll_dir = Path("assets/broll")
        if not broll_dir.exists():
            return []
        clips = sorted(broll_dir.glob("*.mp4"))
        random.shuffle(clips)
        return clips

    def render_reel(self, package: PostPackage, output_dir: Path) -> Path:
        """Synthesize Gemini/edge TTS, compose split-screen B-roll MP4, and burn synced captions."""
        if not package.reel_beats:
            raise ValueError("Cannot render Reel: PostPackage has no reel_beats.")

        output_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = output_dir / "reel.mp4"
        hero_visual = _download_visual(package.article.image_url, referer_url=package.article.url)
        broll_clips = self._discover_broll_clips()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            segment_paths: list[Path] = []
            beats_with_timings: list[tuple[ReelBeat, float, float]] = []
            fps = self.reel_config.fps
            total_beats = len(package.reel_beats)
            timeline_cursor = 0.0

            for idx, beat in enumerate(package.reel_beats):
                audio_path = tmp_dir / f"beat_{idx:02d}.m4a"
                speech_dur = _synthesize_tts(beat.narration, audio_path, self.reel_config)
                clip_dur = speech_dur + 0.22
                beats_with_timings.append((beat, timeline_cursor, timeline_cursor + speech_dur))
                timeline_cursor += clip_dur

                beat_visual = _download_visual(beat.image_url, referer_url=package.article.url)
                top_img = self._render_top_panel(
                    package=package,
                    beat=beat,
                    beat_idx=idx,
                    total_beats=total_beats,
                    beat_visual=beat_visual,
                    hero_visual=hero_visual,
                )
                top_path = tmp_dir / f"top_{idx:02d}.png"
                top_img.save(top_path, format="PNG")

                seg_path = tmp_dir / f"seg_{idx:02d}.mp4"
                n_frames = max(30, int(round(clip_dur * fps)))
                zoom_expr = f"1+0.05*(on/{n_frames})"
                top_vf = (
                    f"scale=1620:1440,zoompan=z='{zoom_expr}':"
                    f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={n_frames}:s={REEL_W}x{HALF_H}:fps={fps}"
                )

                if broll_clips:
                    broll_path = broll_clips[idx % len(broll_clips)].resolve()
                    bot_input = ["-stream_loop", "-1", "-i", str(broll_path)]
                    bot_vf = (
                        f"scale={REEL_W}:{HALF_H}:force_original_aspect_ratio=increase,"
                        f"crop={REEL_W}:{HALF_H},fps={fps},trim=duration={clip_dur:.3f},setpts=PTS-STARTPTS"
                    )
                else:
                    bot_fallback = _build_fallback_background(self.bg_rgb, self.secondary_rgb).resize(
                        (REEL_W, HALF_H), Image.Resampling.LANCZOS
                    )
                    bot_fb_path = tmp_dir / f"bot_fb_{idx:02d}.png"
                    bot_fallback.save(bot_fb_path, format="PNG")
                    bot_input = ["-loop", "1", "-t", f"{clip_dur:.3f}", "-i", str(bot_fb_path)]
                    bot_vf = f"fps={fps}"

                # Save cover_preview.jpg from beat 0 + real broll frame if available
                if idx == 0:
                    bot_preview: Image.Image | None = None
                    if broll_clips:
                        fb_jpg = tmp_dir / "broll_preview_frame.jpg"
                        subprocess.run(
                            ["ffmpeg", "-y", "-ss", "1", "-i", str(broll_clips[0]), "-frames:v", "1", str(fb_jpg)],
                            capture_output=True,
                        )
                        if fb_jpg.exists():
                            bot_preview = Image.open(fb_jpg)
                    full_prev = self._render_beat_frame(
                        package, beat, idx, total_beats, beat_visual, hero_visual, bot_preview
                    )
                    full_prev.save(output_dir / "cover_preview.jpg", format="JPEG", quality=92)

                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(top_path),
                        *bot_input,
                        "-i",
                        str(audio_path),
                        "-filter_complex",
                        (
                            f"[0:v]{top_vf}[top];"
                            f"[1:v]{bot_vf}[bot];"
                            f"[top][bot]vstack=inputs=2,"
                            f"drawbox=x=0:y={HALF_H - 2}:w={REEL_W}:h=4:color=0xFF3B5C@0.95:t=fill,"
                            f"format=yuv420p[v];"
                            f"[2:a]apad=pad_dur=0.22,atrim=0:{clip_dur:.3f}[a]"
                        ),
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
                "\n".join(f"file '{p.name}'" for p in segment_paths),
                encoding="utf-8",
            )
            ass_path = tmp_dir / "captions.ass"
            ass_path.write_text(
                build_synced_ass_subtitles(beats_with_timings, accent_hex=self.brand.accent_color),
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
                        "concat.txt",
                        "-stream_loop",
                        "-1",
                        "-i",
                        str(bg_tracks[0].resolve()),
                        "-filter_complex",
                        f"[0:v]ass=captions.ass[vout];[1:a]volume={vol}[bg];[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                        "-map",
                        "[vout]",
                        "-map",
                        "[aout]",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "20",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-movflags",
                        "+faststart",
                        str(out_mp4.resolve()),
                    ],
                    cwd=tmp_dir,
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
                        "concat.txt",
                        "-vf",
                        "ass=captions.ass",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "20",
                        "-c:a",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(out_mp4.resolve()),
                    ],
                    cwd=tmp_dir,
                    check=True,
                    capture_output=True,
                )

        logger.info("Rendered split-screen Reel MP4 to %s", out_mp4)
        return out_mp4
