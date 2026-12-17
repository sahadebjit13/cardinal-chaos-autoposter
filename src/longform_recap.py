"""Weekly 16:9 Long-Form Valorant & FPS Recap builder + thumbnail generator for YouTube watch hours."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import subprocess
import sys
import tempfile

from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageEnhance, ImageOps

from src.agent import GamingNewsAgent, PostPackage, ReelBeat
from src.config import BrandConfig, ReelConfig, load_settings
from src.news_fetcher import NewsArticle, search_feature_image
from src.reel_maker import (
    _download_visual,
    _synthesize_all_beats_tts,
    select_broll_clips,
)
from src.renderer import (
    _BOLD_FONT_CANDIDATES,
    _build_fallback_background,
    _draw_pill,
    _hex_to_rgb,
    _load_font,
    _wrap_text,
)
from src.state_manager import StateManager
from src.youtube import YouTubePublisher

logger = logging.getLogger("longform_recap")

HD_W = 1920
HD_H = 1080
THUMB_W = 1280
THUMB_H = 720


def render_weekly_thumbnail(
    brand: BrandConfig,
    big_text: str,
    hero_image_url: str | None,
    output_path: Path,
) -> Path:
    """Render a 1280x720 high-contrast YouTube thumbnail (3-5 big words + clear image)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    accent = _hex_to_rgb(brand.accent_color)
    bg = _hex_to_rgb(brand.background_color)

    visual = _download_visual(hero_image_url)
    if visual is not None:
        if visual.mode == "RGBA" and visual.getchannel("A").getextrema()[0] < 245:
            canvas = _build_fallback_background(bg, accent).resize((THUMB_W, THUMB_H), Image.Resampling.LANCZOS).convert("RGBA")
            fitted = ImageOps.contain(visual, (THUMB_W // 2 + 120, THUMB_H - 40), method=Image.Resampling.LANCZOS)
            canvas.alpha_composite(fitted, (THUMB_W - fitted.width - 30, (THUMB_H - fitted.height) // 2))
            base = canvas.convert("RGB")
        else:
            base = ImageOps.fit(visual.convert("RGB"), (THUMB_W, THUMB_H), method=Image.Resampling.LANCZOS, centering=(0.5, 0.25))
            base = ImageEnhance.Contrast(base).enhance(1.12)
    else:
        base = _build_fallback_background(bg, accent).resize((THUMB_W, THUMB_H), Image.Resampling.LANCZOS)

    rgba = base.convert("RGBA")
    grad = Image.new("RGBA", (THUMB_W, THUMB_H), (0, 0, 0, 0))
    for x in range(int(THUMB_W * 0.72)):
        alpha = int(235 * (1.0 - x / (THUMB_W * 0.72)))
        ImageDraw.Draw(grad).line([(x, 0), (x, THUMB_H)], fill=(bg[0], bg[1], bg[2], alpha))
    rgba = Image.alpha_composite(rgba, grad)

    draw = ImageDraw.Draw(rgba, "RGBA")
    pill_font = _load_font(_BOLD_FONT_CANDIDATES, 32)
    _draw_pill(draw, (64, 58), "WEEKLY RECAP", pill_font, fill=(*accent, 245), text_color=(255, 255, 255))

    words = " ".join(big_text.strip().split()[:5]).upper()
    font = _load_font(_BOLD_FONT_CANDIDATES, 108)
    lines = _wrap_text(draw, words, font, int(THUMB_W * 0.56))[:3]
    y = 175
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        draw.text((68, y - bbox[1] + 5), line, font=font, fill=(0, 0, 0, 220))
        draw.text((64, y - bbox[1]), line, font=font, fill=(255, 255, 255, 255))
        y += (bbox[3] - bbox[1]) + 22

    rgba.convert("RGB").save(output_path, format="JPEG", quality=93)
    return output_path


def _render_chapter_frame(
    brand: BrandConfig,
    beat: ReelBeat,
    hero_visual: Image.Image | None,
) -> Image.Image:
    """Render a 1920x1080 16:9 chapter card for the weekly recap episode."""
    accent = _hex_to_rgb(brand.accent_color)
    bg = _hex_to_rgb(brand.background_color)
    base = _build_fallback_background(bg, accent).resize((HD_W, HD_H), Image.Resampling.LANCZOS).convert("RGBA")

    if hero_visual is not None:
        if hero_visual.mode == "RGBA" and hero_visual.getchannel("A").getextrema()[0] < 245:
            fitted = ImageOps.contain(hero_visual, (760, 760), method=Image.Resampling.LANCZOS)
            base.alpha_composite(fitted, (HD_W - fitted.width - 90, (HD_H - fitted.height) // 2))
        else:
            right_box = ImageOps.fit(hero_visual.convert("RGB"), (820, 680), method=Image.Resampling.LANCZOS, centering=(0.5, 0.25))
            mask = Image.new("L", (820, 680), 0)
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, 820, 680), radius=32, fill=255)
            base.paste(right_box.convert("RGBA"), (HD_W - 890, (HD_H - 680) // 2), mask)
            ImageDraw.Draw(base, "RGBA").rounded_rectangle((HD_W - 890, (HD_H - 680) // 2, HD_W - 70, (HD_H + 680) // 2), radius=32, outline=(*accent, 230), width=4)

    draw = ImageDraw.Draw(base, "RGBA")
    pill_font = _load_font(_BOLD_FONT_CANDIDATES, 32)
    _draw_pill(draw, (88, 120), beat.highlight_tag.upper(), pill_font, fill=(*accent, 245), text_color=(255, 255, 255))

    title_font = _load_font(_BOLD_FONT_CANDIDATES, 76)
    lines = _wrap_text(draw, beat.on_screen_title.upper(), title_font, 860)[:4]
    curr_y = 240
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        draw.text((92, curr_y - bbox[1] + 4), line, font=title_font, fill=(0, 0, 0, 200))
        draw.text((88, curr_y - bbox[1]), line, font=title_font, fill=(248, 250, 252, 255))
        curr_y += (bbox[3] - bbox[1]) + 16

    sub_font = _load_font(_BOLD_FONT_CANDIDATES, 34)
    sub_lines = _wrap_text(draw, beat.narration, sub_font, 860)[:4]
    curr_y += 28
    for sline in sub_lines:
        bbox = draw.textbbox((0, 0), sline, font=sub_font)
        draw.text((88, curr_y - bbox[1]), sline, font=sub_font, fill=(203, 213, 225, 255))
        curr_y += (bbox[3] - bbox[1]) + 10

    return base.convert("RGB")


def build_weekly_recap(
    config_path: Path = Path("config/settings.yaml"),
    state_path: Path = Path("data/state.json"),
    output_root: Path = Path("output"),
    upload: bool = False,
) -> dict:
    """Compile top stories from the past 7 days into a 16:9 Weekly Recap video + thumbnail."""
    load_dotenv(".env")
    settings = load_settings(config_path)
    state = StateManager.load(state_path)

    cutoff = datetime.now(timezone.utc) - timedelta(days=7)
    weekly_posts = []
    for rec in state.posted_articles:
        try:
            dt = datetime.fromisoformat(rec.posted_at)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt >= cutoff:
                weekly_posts.append(rec)
        except ValueError:
            continue
    if not weekly_posts:
        weekly_posts = state.posted_articles[-5:]
    if not weekly_posts:
        return {"status": "skipped", "reason": "No recent stories in state.json."}

    weekly_posts.sort(key=lambda r: r.engagement_score, reverse=True)
    chosen = weekly_posts[:5]

    agent = GamingNewsAgent(settings.ai, settings.brand, settings.posting)
    stories_text = "\n".join(
        f"- {r.headline or r.title} (Source: {r.source}, views: {r.yt_views + r.ig_views})"
        for r in chosen
    )
    prompt = f"""You host the Weekly Valorant & FPS Breakdown for {settings.brand.name}.
Here are this week's biggest stories:
{stories_text}

Task: Write a chaptered 2-4 minute (16:9 YouTube) weekly recap script with 1 intro chapter, 1 chapter per story, and 1 outro debate chapter.
Include our honest creator opinion on each story, plus a punchy 3-5 word thumbnail title and YouTube SEO title under 60 chars.

Return strict JSON:
{{
  "yt_title": "STRING",
  "thumbnail_text": "STRING",
  "debate_question": "STRING",
  "chapters": [
    {{"highlight_tag": "STRING", "on_screen_title": "STRING", "narration": "STRING", "image_query": "STRING"}}
  ],
  "hashtags": ["STRING"]
}}"""
    data = agent._call_json(prompt)

    chapters: list[ReelBeat] = []
    used_urls: set[str] = set()
    for raw in data.get("chapters") or []:
        title = str(raw.get("on_screen_title") or "").strip()
        narr = str(raw.get("narration") or "").strip()
        if not (title and narr):
            continue
        q = str(raw.get("image_query") or "").strip()
        img_url = search_feature_image(q, exclude_urls=used_urls) if q else None
        if img_url:
            used_urls.add(img_url)
        chapters.append(
            ReelBeat(
                on_screen_title=title,
                narration=narr,
                highlight_tag=str(raw.get("highlight_tag") or "WEEKLY RECAP").upper()[:20],
                image_url=img_url,
            )
        )
    if not chapters:
        raise RuntimeError("Weekly recap generated 0 chapters.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = output_root / f"weekly_recap_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = run_dir / "weekly_recap.mp4"
    thumb_path = run_dir / "thumbnail.jpg"

    render_weekly_thumbnail(
        settings.brand,
        str(data.get("thumbnail_text") or "VALORANT WEEKLY DRAMA"),
        chapters[0].image_url,
        thumb_path,
    )

    broll = select_broll_clips(Path("assets/broll"), count=len(chapters), recent_used=state.recent_broll_clips)
    chapter_timestamps: list[str] = []
    cursor = 0.0

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        beat_audio = _synthesize_all_beats_tts(chapters, tmp_dir, settings.reel)
        seg_paths: list[Path] = []
        for idx, ch in enumerate(chapters):
            audio_path, dur = beat_audio[idx]
            clip_dur = dur + 0.25
            mins, secs = divmod(int(cursor), 60)
            chapter_timestamps.append(f"{mins:02d}:{secs:02d} {ch.on_screen_title}")
            cursor += clip_dur

            hero_img = _download_visual(ch.image_url)
            frame = _render_chapter_frame(settings.brand, ch, hero_img)
            img_path = tmp_dir / f"ch_{idx:02d}.png"
            frame.save(img_path, format="PNG")
            seg_path = tmp_dir / f"seg_{idx:02d}.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-t",
                    f"{clip_dur:.3f}",
                    "-i",
                    str(img_path),
                    "-i",
                    str(audio_path),
                    "-vf",
                    f"fps={settings.reel.fps},format=yuv420p",
                    "-af",
                    f"apad=pad_dur=0.25,atrim=0:{clip_dur:.3f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "21",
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
            seg_paths.append(seg_path)

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.name}'" for p in seg_paths), encoding="utf-8")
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
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_mp4.resolve()),
            ],
            cwd=tmp_dir,
            check=True,
            capture_output=True,
        )

    chapters_block = "Chapters:\n" + "\n".join(chapter_timestamps)
    yt_title = str(data.get("yt_title") or "This Week in Valorant & VCT Drama").strip()
    pkg = PostPackage(
        article=NewsArticle(
            title=yt_title,
            url="https://www.youtube.com/@cardinalchaos",
            source="Cardinal Chaos Weekly Recap",
            published_at=datetime.now(timezone.utc),
            summary=chapters_block,
        ),
        post_format="reel",
        category_tag="WEEKLY RECAP",
        headline=yt_title,
        yt_title=yt_title,
        subheadline="Weekly Valorant Recap",
        reel_beats=chapters,
        caption=f"This week's biggest Valorant controversies, VCT results, and patch updates broken down.\n\n{chapters_block}",
        hashtags=[str(t).strip() for t in (data.get("hashtags") or ["#Valorant", "#VCT", "#ValorantUpdates"])],
        debate_question=str(data.get("debate_question") or "Which story surprised you most this week?"),
        series_format="weekly_recap",
    )

    yt_url = None
    if upload:
        yt_pub = YouTubePublisher(settings.youtube)
        if yt_pub.is_configured():
            up = yt_pub.publish(out_mp4, pkg, is_short=False, thumbnail_path=thumb_path)
            yt_url = up.url
            state.last_weekly_recap_at = datetime.now(timezone.utc).isoformat()
            state.latest_weekly_recap_url = yt_url
            state.save(retention_days=settings.posting.history_retention_days)

    return {
        "status": "ok",
        "video_path": str(out_mp4),
        "thumbnail_path": str(thumb_path),
        "yt_title": yt_title,
        "youtube_url": yt_url,
        "chapters": chapter_timestamps,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build Weekly 16:9 Valorant Recap Video")
    parser.add_argument("--config", type=Path, default=Path("config/settings.yaml"))
    parser.add_argument("--state", type=Path, default=Path("data/state.json"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--upload", action="store_true", help="Upload 16:9 episode + thumbnail to YouTube")
    args = parser.parse_args()
    res = build_weekly_recap(
        config_path=args.config,
        state_path=args.state,
        output_root=args.output,
        upload=args.upload,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
