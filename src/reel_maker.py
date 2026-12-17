"""Automated 1080x1920 full-canvas gaming Reels generator with B-roll, synced captions, and Gemini TTS."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import logging
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile

import edge_tts
from google import genai
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps, ImageStat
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


def choose_next_layout_mode(recent_layouts: list[str], available: list[str] | None = None) -> str:
    """Alternate layout modes across uploads so consecutive videos look distinct."""
    modes = available or ["split_screen", "gameplay_overlay"]
    if not modes:
        return "split_screen"
    last = recent_layouts[-1] if recent_layouts else ""
    for mode in modes:
        if mode != last:
            return mode
    return modes[0]


def _download_visual(image_url: str | None, referer_url: str | None = None) -> Image.Image | None:
    if not image_url:
        return None
    low_url = image_url.lower()
    if any(host in low_url for host in ("wikimedia.org", "wikipedia.org", "liquipedia.net")):
        headers = {
            "User-Agent": "CardinalChaosAutoposter/1.0 (https://github.com/sahadebjit13/cardinal-chaos-autoposter)",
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
        if img.width < 180 or img.height < 64:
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

    client = genai.Client(
        api_key=api_key,
        http_options={
            "api_version": "v1beta",
            "timeout": 45000,
            "retry_options": {"attempts": 1},
        },
    )
    voices_to_try = list(dict.fromkeys([reel_config.gemini_voice, "Puck"]))
    for model_name in ("gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"):
        for voice_id in voices_to_try:
            try:
                content_item: dict = {"type": "text", "text": text}
                if reel_config.gemini_tts_style:
                    content_item["annotations"] = [
                        {
                            "type": "speech_metadata",
                            "style": reel_config.gemini_tts_style,
                        }
                    ]
                interaction = client.interactions.create(
                    model=model_name,
                    input=[{"type": "user_input", "content": [content_item]}],
                    response_format={"type": "audio"},
                    generation_config={"speech_config": [{"voice": voice_id}]},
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
                logger.warning("Gemini TTS (%s, voice=%s) failed: %s", model_name, voice_id, exc)
    return False


def _detect_silence_midpoints(audio_path: Path) -> list[float]:
    """Use ffmpeg silencedetect to find natural pause midpoints in seconds."""
    res = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(audio_path),
            "-af",
            "silencedetect=noise=-36dB:d=0.10",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    starts: list[float] = []
    midpoints: list[float] = []
    for line in res.stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            starts.append(float(m_start.group(1)))
            continue
        m_end = re.search(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", line)
        if m_end:
            end_t = float(m_end.group(1))
            dur_t = float(m_end.group(2))
            midpoints.append(max(0.0, end_t - dur_t / 2.0))
    return sorted(midpoints)


def pick_beat_split_points(
    narrations: list[str],
    total_duration: float,
    silence_midpoints: list[float],
) -> list[tuple[float, float]]:
    """Compute (start, end) audio slice windows aligned to natural pauses when available."""
    n = len(narrations)
    if n <= 1:
        return [(0.0, total_duration)]

    weights = [max(4, len(t.strip())) for t in narrations]
    total_w = sum(weights)
    boundaries: list[float] = [0.0]
    cum = 0
    for i in range(n - 1):
        cum += weights[i]
        target = total_duration * (cum / total_w)
        prev = boundaries[-1]
        min_t = prev + 0.8
        max_t = total_duration - (n - 1 - i) * 0.8
        candidates = [
            m for m in silence_midpoints
            if min_t <= m <= max_t and abs(m - target) <= 1.35
        ]
        chosen = min(candidates, key=lambda m: abs(m - target)) if candidates else min(max(target, min_t), max_t)
        boundaries.append(chosen)
    boundaries.append(total_duration)
    return [(boundaries[i], boundaries[i + 1]) for i in range(n)]


def _synthesize_all_beats_tts(
    beats: list[ReelBeat],
    tmp_dir: Path,
    reel_config: ReelConfig,
) -> list[tuple[Path, float]]:
    """Synthesize narration for all beats (1 Gemini TTS call + silence split, or edge-tts fallback)."""
    narrations = [b.narration.strip() for b in beats]
    combined_script = " ".join(narrations)
    raw_wav = tmp_dir / "full_raw.wav"
    trimmed_wav = tmp_dir / "full_trimmed.wav"

    used_gemini = False
    if reel_config.tts_provider == "gemini":
        used_gemini = _synthesize_gemini_tts(combined_script, raw_wav, reel_config)

    if used_gemini and raw_wav.exists():
        tempo = max(0.85, min(1.35, float(reel_config.audio_tempo)))
        af_parts = [
            "silenceremove=start_periods=1:start_threshold=-42dB",
            "areverse",
            "silenceremove=start_periods=1:start_threshold=-42dB",
            "areverse",
        ]
        if abs(tempo - 1.0) > 0.01:
            af_parts.append(f"atempo={tempo:.2f}")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_wav),
                "-af",
                ",".join(af_parts),
                str(trimmed_wav),
            ],
            check=True,
            capture_output=True,
        )
        total_dur = _probe_duration(trimmed_wav)
        silences = _detect_silence_midpoints(trimmed_wav)
        windows = pick_beat_split_points(narrations, total_dur, silences)

        results: list[tuple[Path, float]] = []
        for idx, (start_t, end_t) in enumerate(windows):
            out_m4a = tmp_dir / f"beat_{idx:02d}.m4a"
            seg_dur = max(1.2, end_t - start_t)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{start_t:.3f}",
                    "-t",
                    f"{seg_dur:.3f}",
                    "-i",
                    str(trimmed_wav),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    str(out_m4a),
                ],
                check=True,
                capture_output=True,
            )
            results.append((out_m4a, _probe_duration(out_m4a)))
        return results

    # Fallback: edge-tts per beat (zero rate-limit risk)
    results = []
    for idx, text in enumerate(narrations):
        mp3_tmp = tmp_dir / f"beat_{idx:02d}.edge.mp3"
        out_m4a = tmp_dir / f"beat_{idx:02d}.m4a"
        asyncio.run(
            _synthesize_edge_tts_async(
                text,
                mp3_tmp,
                voice=reel_config.voice,
                rate=reel_config.voice_rate,
            )
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_tmp), "-c:a", "aac", "-b:a", "192k", str(out_m4a)],
            check=True,
            capture_output=True,
        )
        mp3_tmp.unlink(missing_ok=True)
        results.append((out_m4a, _probe_duration(out_m4a)))
    return results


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
Style: CapCut,DejaVu Sans,50,&H00FFFFFF,{accent_ass},&H0005070C,&HB0000000,-1,0,0,0,100,100,0.5,0,1,6,3,2,135,155,720,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for beat, start_t, end_t in beats_with_timings:
        words = beat.narration.strip().split()
        if not words:
            continue
        chunks: list[str] = []
        current: list[str] = []
        for word in words:
            candidate = " ".join([*current, word])
            if current and (len(candidate) > 16 or len(current) >= 3):
                chunks.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            chunks.append(" ".join(current))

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
            events.append(
                f"Dialogue: 0,{t0},{t1},CapCut,,0,0,0,,{{\\fscx94\\fscy94\\t(0,70,\\fscx100\\fscy100)}}{safe_txt}"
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


def select_broll_clips(
    broll_dir: Path,
    count: int,
    recent_used: list[str] | None = None,
) -> list[Path]:
    """Pick B-roll clips prioritizing unused files before rotating least-recently-used ones."""
    if count <= 0 or not broll_dir.exists():
        return []
    all_clips = sorted(broll_dir.glob("*.mp4"))
    if not all_clips:
        return []

    recent_list = recent_used or []
    recent_set = set(recent_list)
    fresh = [p for p in all_clips if p.name not in recent_set]
    random.shuffle(fresh)

    # Order previously-used clips from oldest-used to most-recently-used
    rank = {name: idx for idx, name in enumerate(recent_list)}
    older = sorted([p for p in all_clips if p.name in recent_set], key=lambda p: rank.get(p.name, -1))

    ordered = fresh + older
    return [ordered[i % len(ordered)] for i in range(count)]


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
        self.last_used_broll: list[str] = []

    @staticmethod
    def _progress_bar_geometry(total_beats: int) -> tuple[int, int, int, int, int]:
        margin_x = 56
        bar_y = 192
        bar_h = 8
        gap = 12
        bar_w = (REEL_W - margin_x * 2 - gap * (total_beats - 1)) // max(1, total_beats)
        return margin_x, bar_y, bar_w, bar_h, gap

    def _render_top_panel(
        self,
        package: PostPackage,
        beat: ReelBeat,
        beat_idx: int,
        total_beats: int,
        beat_visual: Image.Image | None,
        hero_visual: Image.Image | None,
        fill_active_bar: bool = True,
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
                fitted = ImageOps.contain(visual, (REEL_W - 120, HALF_H - 220), method=Image.Resampling.LANCZOS)
                px = (REEL_W - fitted.width) // 2
                py = max(130, (HALF_H - fitted.height) // 2)

                # Give dark monochrome transparent logos (e.g. esports team crests) a light pill backdrop
                alpha_mask = fitted.getchannel("A")
                mean_luma = (
                    ImageStat.Stat(fitted.convert("L"), mask=alpha_mask).mean[0]
                    if alpha_mask.getbbox()
                    else 255.0
                )
                if mean_luma < 75:
                    pad_x, pad_y = 48, 36
                    card_box = (
                        max(40, px - pad_x),
                        max(110, py - pad_y),
                        min(REEL_W - 40, px + fitted.width + pad_x),
                        min(HALF_H - 120, py + fitted.height + pad_y),
                    )
                    overlay = Image.new("RGBA", (REEL_W, HALF_H), (0, 0, 0, 0))
                    odraw = ImageDraw.Draw(overlay, "RGBA")
                    odraw.rounded_rectangle(card_box, radius=28, fill=(238, 242, 248, 242))
                    rgba_base = Image.alpha_composite(rgba_base, overlay)
                elif alpha_mask:
                    fitted = ImageOps.contain(visual, (REEL_W - 80, HALF_H - 90), method=Image.Resampling.LANCZOS)
                    px = (REEL_W - fitted.width) // 2
                    py = max(70, HALF_H - fitted.height)

                rgba_base.alpha_composite(fitted, (px, py))
                canvas = rgba_base.convert("RGB")
            else:
                rgb_vis = visual.convert("RGB")
                aspect = rgb_vis.width / max(1, rgb_vis.height)
                if aspect < 0.65 or aspect > 2.2:
                    blur_bg = ImageOps.fit(rgb_vis, (REEL_W, HALF_H), method=Image.Resampling.LANCZOS)
                    blur_bg = ImageEnhance.Brightness(blur_bg.filter(ImageFilter.GaussianBlur(24))).enhance(0.42)
                    fg = ImageOps.contain(rgb_vis, (REEL_W - 140, HALF_H - 220), method=Image.Resampling.LANCZOS)
                    bx = (REEL_W - fg.width) // 2
                    by = max(120, (HALF_H - fg.height) // 2)
                    blur_bg.paste(fg, (bx, by))
                    canvas = ImageEnhance.Contrast(blur_bg).enhance(1.06)
                elif rgb_vis.height >= rgb_vis.width * 0.85:
                    canvas = ImageOps.fit(
                        rgb_vis,
                        (REEL_W, HALF_H),
                        method=Image.Resampling.LANCZOS,
                        centering=(0.5, 0.22),
                    )
                    canvas = ImageEnhance.Contrast(canvas).enhance(1.06)
                else:
                    canvas = ImageOps.fit(
                        rgb_vis, (REEL_W, HALF_H), method=Image.Resampling.LANCZOS
                    )
                    canvas = ImageEnhance.Contrast(canvas).enhance(1.06)
        else:
            canvas = _build_fallback_background(self.bg_rgb, self.accent_rgb).resize(
                (REEL_W, HALF_H), Image.Resampling.LANCZOS
            )

        rgba = _apply_top_and_bottom_scrims(canvas, self.bg_rgb)
        draw = ImageDraw.Draw(rgba, "RGBA")

        margin_x, bar_y, bar_w, bar_h, gap = self._progress_bar_geometry(total_beats)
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

        # Progress bar tracks (completed beats filled, active beat animated by ffmpeg)
        for i in range(total_beats):
            bx0 = margin_x + i * (bar_w + gap)
            is_filled = i < beat_idx or (fill_active_bar and i == beat_idx)
            color = self.accent_rgb if is_filled else (255, 255, 255, 70)
            draw.rounded_rectangle((bx0, bar_y, bx0 + bar_w, bar_y + bar_h), radius=4, fill=color)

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

    def _render_overlay_hud(
        self,
        package: PostPackage,
        beat: ReelBeat,
        beat_idx: int,
        total_beats: int,
        beat_visual: Image.Image | None,
        hero_visual: Image.Image | None,
        fill_active_bar: bool = True,
    ) -> Image.Image:
        """Render a transparent 1080x960 top HUD (floating story photo card + pills + title) over full-bleed gameplay."""
        rgba = Image.new("RGBA", (REEL_W, HALF_H), (0, 0, 0, 0))
        grad = Image.new("L", (1, HALF_H), 0)
        for y in range(HALF_H):
            t = y / HALF_H
            alpha = int(215 * (1.0 - t * 0.72))
            grad.putpixel((0, y), alpha)
        alpha_band = grad.resize((REEL_W, HALF_H))
        tint = Image.new("RGBA", (REEL_W, HALF_H), (*self.bg_rgb, 255))
        tint.putalpha(alpha_band)
        rgba = Image.alpha_composite(rgba, tint)

        margin_x, bar_y, bar_w, bar_h, gap = self._progress_bar_geometry(total_beats)
        draw = ImageDraw.Draw(rgba, "RGBA")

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
            fill=(18, 22, 34, 225),
            text_color=self.text_rgb,
            align_right=True,
        )

        for i in range(total_beats):
            bx0 = margin_x + i * (bar_w + gap)
            is_filled = i < beat_idx or (fill_active_bar and i == beat_idx)
            color = (*self.accent_rgb, 255) if is_filled else (255, 255, 255, 75)
            draw.rounded_rectangle((bx0, bar_y, bx0 + bar_w, bar_y + bar_h), radius=4, fill=color)

        # Floating photo card in the upper-middle zone (only draw card frame if we have a real visual)
        visual = beat_visual or hero_visual
        card_w, card_h = REEL_W - margin_x * 2, 460
        card_x, card_y = margin_x, 185
        if visual is not None:
            has_alpha = visual.mode == "RGBA" and visual.getchannel("A").getextrema()[0] < 245
            if has_alpha:
                mean_luma = (
                    ImageStat.Stat(visual.convert("L"), mask=visual.getchannel("A")).mean[0]
                    if visual.getchannel("A").getbbox()
                    else 255.0
                )
                bg_rgba = (238, 242, 248, 245) if mean_luma < 75 else (20, 24, 38, 240)
                card_surface = Image.new("RGBA", (card_w, card_h), bg_rgba)
                fitted = ImageOps.contain(visual, (card_w - 56, card_h - 44), method=Image.Resampling.LANCZOS)
                card_surface.alpha_composite(fitted, ((card_w - fitted.width) // 2, (card_h - fitted.height) // 2))
            else:
                rgb_vis = visual.convert("RGB")
                centering = (0.5, 0.22) if rgb_vis.height >= rgb_vis.width * 0.85 else (0.5, 0.5)
                fitted_rgb = ImageOps.fit(rgb_vis, (card_w, card_h), method=Image.Resampling.LANCZOS, centering=centering)
                card_surface = fitted_rgb.convert("RGBA")

            mask = Image.new("L", (card_w, card_h), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, card_w, card_h), radius=24, fill=255)
            rgba.paste(card_surface, (card_x, card_y), mask)
            draw.rounded_rectangle((card_x, card_y, card_x + card_w, card_y + card_h), radius=24, outline=(*self.accent_rgb, 230), width=4)
            curr_y = card_y + card_h + 26
        else:
            curr_y = 260

        title_font = _load_font(_BOLD_FONT_CANDIDATES, 54)
        title_lines = _wrap_text(draw, beat.on_screen_title.upper(), title_font, REEL_W - margin_x * 2)[:2]
        for line in title_lines:
            bbox = draw.textbbox((0, 0), line, font=title_font)
            draw.text((margin_x + 2, curr_y - bbox[1] + 3), line, font=title_font, fill=(0, 0, 0, 210))
            draw.text((margin_x, curr_y - bbox[1]), line, font=title_font, fill=self.text_rgb)
            curr_y += (bbox[3] - bbox[1]) + 10

        return rgba

    def _render_beat_frame(
        self,
        package: PostPackage,
        beat: ReelBeat,
        beat_idx: int,
        total_beats: int,
        beat_visual: Image.Image | None,
        hero_visual: Image.Image | None,
        bottom_visual: Image.Image | None = None,
        layout_mode: str = "split_screen",
    ) -> Image.Image:
        """Compose a full 1080x1920 preview frame for either split_screen or gameplay_overlay."""
        if layout_mode == "gameplay_overlay":
            if bottom_visual is not None:
                full = ImageOps.fit(bottom_visual.convert("RGB"), (REEL_W, REEL_H), method=Image.Resampling.LANCZOS).convert("RGBA")
            else:
                full = _build_fallback_background(self.bg_rgb, self.secondary_rgb).resize((REEL_W, REEL_H), Image.Resampling.LANCZOS).convert("RGBA")
            hud = self._render_overlay_hud(package, beat, beat_idx, total_beats, beat_visual, hero_visual)
            full.alpha_composite(hud, (0, 0))
            return full.convert("RGB")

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

    def render_reel(
        self,
        package: PostPackage,
        output_dir: Path,
        recent_broll: list[str] | None = None,
        layout_mode: str = "split_screen",
    ) -> Path:
        """Synthesize Gemini/edge TTS, compose split-screen or full-bleed overlay B-roll MP4, and burn synced captions."""
        if not package.reel_beats:
            raise ValueError("Cannot render Reel: PostPackage has no reel_beats.")

        output_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = output_dir / "reel.mp4"
        hero_visual = _download_visual(package.article.image_url, referer_url=package.article.url)
        downloaded_beats = [
            _download_visual(beat.image_url, referer_url=package.article.url)
            for beat in package.reel_beats
        ]
        fallback_pool = [v for v in ([hero_visual] + downloaded_beats) if v is not None]

        broll_clips = select_broll_clips(
            Path("assets/broll"),
            count=len(package.reel_beats),
            recent_used=recent_broll,
        )
        self.last_used_broll = [p.name for p in broll_clips]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            segment_paths: list[Path] = []
            beats_with_timings: list[tuple[ReelBeat, float, float]] = []
            fps = self.reel_config.fps
            total_beats = len(package.reel_beats)
            timeline_cursor = 0.0
            last_good_visual: Image.Image | None = hero_visual

            beat_audio_list = _synthesize_all_beats_tts(package.reel_beats, tmp_dir, self.reel_config)

            for idx, beat in enumerate(package.reel_beats):
                audio_path, speech_dur = beat_audio_list[idx]
                clip_dur = speech_dur + 0.06
                beats_with_timings.append((beat, timeline_cursor, timeline_cursor + speech_dur))
                timeline_cursor += clip_dur

                beat_visual = downloaded_beats[idx]
                if beat_visual is not None:
                    last_good_visual = beat_visual
                elif hero_visual is not None:
                    beat_visual = hero_visual
                elif last_good_visual is not None:
                    beat_visual = last_good_visual
                elif fallback_pool:
                    beat_visual = fallback_pool[idx % len(fallback_pool)]
                if layout_mode == "gameplay_overlay":
                    top_img = self._render_overlay_hud(
                        package=package,
                        beat=beat,
                        beat_idx=idx,
                        total_beats=total_beats,
                        beat_visual=beat_visual,
                        hero_visual=hero_visual,
                        fill_active_bar=False,
                    )
                else:
                    top_img = self._render_top_panel(
                        package=package,
                        beat=beat,
                        beat_idx=idx,
                        total_beats=total_beats,
                        beat_visual=beat_visual,
                        hero_visual=hero_visual,
                        fill_active_bar=False,
                    )
                top_path = tmp_dir / f"top_{idx:02d}.png"
                top_img.save(top_path, format="PNG")

                margin_x, bar_y, bar_w, bar_h, gap = self._progress_bar_geometry(total_beats)
                bx0 = margin_x + idx * (bar_w + gap)

                active_fill_path = tmp_dir / f"fill_{idx:02d}.png"
                Image.new("RGBA", (bar_w, bar_h), (*self.accent_rgb, 255)).save(active_fill_path, format="PNG")

                left_mask_path = tmp_dir / f"lmask_{idx:02d}.png"
                top_img.crop((0, bar_y, bx0, bar_y + bar_h)).save(left_mask_path, format="PNG")

                seg_path = tmp_dir / f"seg_{idx:02d}.mp4"
                start_x = bx0 - bar_w
                top_vf = f"fps={fps}"
                target_h = REEL_H if layout_mode == "gameplay_overlay" else HALF_H

                if broll_clips:
                    broll_path = broll_clips[idx % len(broll_clips)].resolve()
                    bot_input = ["-stream_loop", "-1", "-i", str(broll_path)]
                    bot_vf = (
                        f"scale={REEL_W}:{target_h}:force_original_aspect_ratio=increase,"
                        f"crop={REEL_W}:{target_h},fps={fps},trim=duration={clip_dur:.3f},setpts=PTS-STARTPTS"
                    )
                else:
                    bot_fallback = _build_fallback_background(self.bg_rgb, self.secondary_rgb).resize(
                        (REEL_W, target_h), Image.Resampling.LANCZOS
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
                        package, beat, idx, total_beats, beat_visual, hero_visual, bot_preview, layout_mode=layout_mode
                    )
                    full_prev.save(output_dir / "cover_preview.jpg", format="JPEG", quality=92)

                if layout_mode == "gameplay_overlay":
                    filter_complex = (
                        f"[1:v]{bot_vf}[bg];"
                        f"[0:v]{top_vf}[hud];"
                        f"[bg][hud]overlay=0:0:shortest=1[with_hud];"
                        f"[with_hud][3:v]overlay=x='{start_x}+{bar_w}*min(1,t/{clip_dur:.3f})':y={bar_y}:shortest=1[with_prog];"
                        f"[with_prog][4:v]overlay=x=0:y={bar_y}:shortest=1,format=yuv420p[v];"
                        f"[2:a]apad=pad_dur=0.06,atrim=0:{clip_dur:.3f}[a]"
                    )
                else:
                    filter_complex = (
                        f"[0:v]{top_vf}[top_base];"
                        f"[top_base][3:v]overlay=x='{start_x}+{bar_w}*min(1,t/{clip_dur:.3f})':y={bar_y}:shortest=1[top_prog];"
                        f"[top_prog][4:v]overlay=x=0:y={bar_y}:shortest=1[top];"
                        f"[1:v]{bot_vf}[bot];"
                        f"[top][bot]vstack=inputs=2,"
                        f"drawbox=x=0:y={HALF_H - 2}:w={REEL_W}:h=4:color=0xFF3B5C@0.95:t=fill,"
                        f"format=yuv420p[v];"
                        f"[2:a]apad=pad_dur=0.06,atrim=0:{clip_dur:.3f}[a]"
                    )

                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-loop",
                        "1",
                        "-t",
                        f"{clip_dur:.3f}",
                        "-i",
                        str(top_path),
                        *bot_input,
                        "-i",
                        str(audio_path),
                        "-loop",
                        "1",
                        "-t",
                        f"{clip_dur:.3f}",
                        "-i",
                        str(active_fill_path),
                        "-loop",
                        "1",
                        "-t",
                        f"{clip_dur:.3f}",
                        "-i",
                        str(left_mask_path),
                        "-filter_complex",
                        filter_complex,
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

        logger.info("Rendered %s Reel MP4 to %s", layout_mode, out_mp4)
        return out_mp4
