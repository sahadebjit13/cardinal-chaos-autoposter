"""Pillow-based 1080x1350 Instagram news card and carousel slide renderer."""

from __future__ import annotations

from io import BytesIO
import logging
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps
import requests

from src.agent import CarouselSlide, PostPackage
from src.config import BrandConfig
from src.news_fetcher import DEFAULT_HEADERS

logger = logging.getLogger(__name__)

CANVAS_W = 1080
CANVAS_H = 1350

_BOLD_FONT_CANDIDATES = [
    "assets/fonts/Inter-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

_REGULAR_FONT_CANDIDATES = [
    "assets/fonts/Inter-Regular.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return (255, 59, 92)
    return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))


def _load_font(candidates: Iterable[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in candidates:
        path = Path(path_str)
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _download_hero_image(image_url: str | None, referer_url: str | None = None) -> Image.Image | None:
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
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        if img.width < 200 or img.height < 200:
            return None
        return img
    except Exception as exc:
        logger.warning("Failed to download hero image %s: %s", image_url, exc)
        return None


def _build_fallback_background(bg_rgb: tuple[int, int, int], accent_rgb: tuple[int, int, int]) -> Image.Image:
    base = Image.new("RGB", (CANVAS_W, CANVAS_H), bg_rgb)
    overlay = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.ellipse((-220, -180, 680, 720), fill=(*accent_rgb, 65))
    draw.ellipse((450, 700, 1320, 1570), fill=(124, 58, 237, 55))
    overlay = overlay.filter(ImageFilter.GaussianBlur(90))
    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def _apply_vertical_gradient(img: Image.Image, bg_rgb: tuple[int, int, int]) -> Image.Image:
    """Apply top and bottom dark gradient scrims for crisp text readability."""
    grad = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grad)

    # Top subtle scrim (0 -> 240px)
    for y in range(240):
        alpha = int(165 * (1.0 - y / 240.0))
        draw.line([(0, y), (CANVAS_W, y)], fill=(*bg_rgb, alpha))

    # Bottom heavy editorial scrim (480 -> CANVAS_H)
    start_y = 460
    span = CANVAS_H - start_y
    for y in range(start_y, CANVAS_H):
        progress = (y - start_y) / span
        eased = progress ** 1.45
        alpha = int(248 * min(1.0, eased * 1.12))
        draw.line([(0, y), (CANVAS_W, y)], fill=(*bg_rgb, alpha))

    return Image.alpha_composite(img.convert("RGBA"), grad).convert("RGB")


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    text_color: tuple[int, int, int],
    pad_x: int = 24,
    pad_y: int = 12,
    align_right: bool = False,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    w = tw + pad_x * 2
    h = th + pad_y * 2
    x0 = xy[0] - w if align_right else xy[0]
    y0 = xy[1]
    rect = (x0, y0, x0 + w, y0 + h)
    draw.rounded_rectangle(rect, radius=h // 2, fill=fill)
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), text, font=font, fill=text_color)
    return rect


def _paste_rounded_image(
    canvas: Image.Image,
    photo: Image.Image,
    box: tuple[int, int, int, int],
    radius: int = 22,
) -> None:
    """Center-crop photo to box size, round corners, and alpha-paste onto RGBA canvas."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    fitted = ImageOps.fit(photo, (w, h), method=Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (w, h), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    canvas.paste(fitted, (x0, y0), mask)


def _measure_block_height(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    line_gap: int,
) -> int:
    if not lines:
        return 0
    total = 0
    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        total += bbox[3] - bbox[1]
        if idx < len(lines) - 1:
            total += line_gap
    return total


class PostRenderer:
    """Renders Instagram-ready 1080x1350 JPEG graphics for single and carousel posts."""

    def __init__(self, brand: BrandConfig):
        self.brand = brand
        self.bg_rgb = _hex_to_rgb(brand.background_color)
        self.accent_rgb = _hex_to_rgb(brand.accent_color)
        self.secondary_rgb = _hex_to_rgb(brand.secondary_color)
        self.text_rgb = _hex_to_rgb(brand.text_color)
        self.muted_rgb = _hex_to_rgb(brand.muted_color)

    def _fit_headline_font(
        self,
        draw: ImageDraw.ImageDraw,
        headline: str,
        max_width: int,
        max_lines: int = 4,
    ) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str]]:
        for size in (64, 58, 52, 46):
            font = _load_font(_BOLD_FONT_CANDIDATES, size)
            lines = _wrap_text(draw, headline, font, max_width)
            if len(lines) <= max_lines:
                return font, lines
        font = _load_font(_BOLD_FONT_CANDIDATES, 42)
        lines = _wrap_text(draw, headline, font, max_width)[:max_lines]
        return font, lines

    def _render_cover_slide(
        self,
        package: PostPackage,
        hero: Image.Image | None,
        total_slides: int,
    ) -> Image.Image:
        if hero is not None:
            canvas = ImageOps.fit(hero, (CANVAS_W, CANVAS_H), method=Image.Resampling.LANCZOS)
            canvas = ImageEnhance.Contrast(canvas).enhance(1.06)
        else:
            canvas = _build_fallback_background(self.bg_rgb, self.accent_rgb)

        canvas = _apply_vertical_gradient(canvas, self.bg_rgb)
        rgba = canvas.convert("RGBA")
        draw = ImageDraw.Draw(rgba, "RGBA")

        margin_x = 64
        max_text_w = CANVAS_W - margin_x * 2

        # Top header pills
        pill_font = _load_font(_BOLD_FONT_CANDIDATES, 24)
        _draw_pill(
            draw,
            (margin_x, 56),
            package.category_tag.upper(),
            pill_font,
            fill=(*self.accent_rgb, 245),
            text_color=(255, 255, 255),
        )
        _draw_pill(
            draw,
            (CANVAS_W - margin_x, 56),
            self.brand.handle,
            pill_font,
            fill=(20, 24, 36, 225),
            text_color=self.text_rgb,
            align_right=True,
        )

        # Bottom text stack computed upward from footer
        footer_y = CANVAS_H - 94
        footer_font = _load_font(_BOLD_FONT_CANDIDATES, 22)
        source_label = f"SOURCE: {package.article.source.upper()}"
        draw.text((margin_x, footer_y + 10), source_label, font=footer_font, fill=self.muted_rgb)

        if total_slides > 1:
            _draw_pill(
                draw,
                (CANVAS_W - margin_x, footer_y - 2),
                f"SWIPE 1/{total_slides}  >",
                footer_font,
                fill=(*self.accent_rgb, 235),
                text_color=(255, 255, 255),
                pad_x=22,
                pad_y=10,
                align_right=True,
            )
        else:
            bbox = draw.textbbox((0, 0), self.brand.name, font=footer_font)
            draw.text(
                (CANVAS_W - margin_x - (bbox[2] - bbox[0]), footer_y + 10),
                self.brand.name,
                font=footer_font,
                fill=self.text_rgb,
            )

        # Divider line above footer
        draw.line([(margin_x, footer_y - 26), (CANVAS_W - margin_x, footer_y - 26)], fill=(255, 255, 255, 45), width=2)

        sub_font = _load_font(_REGULAR_FONT_CANDIDATES, 32)
        sub_lines = _wrap_text(draw, package.subheadline, sub_font, max_text_w)[:3]
        sub_gap = 10
        sub_h = _measure_block_height(draw, sub_lines, sub_font, sub_gap)

        headline_font, head_lines = self._fit_headline_font(draw, package.headline, max_text_w)
        head_gap = 14
        head_h = _measure_block_height(draw, head_lines, headline_font, head_gap)

        sub_top = (footer_y - 54) - sub_h
        head_top = sub_top - (26 if sub_lines else 0) - head_h

        # Accent bar above headline
        bar_y = head_top - 26
        draw.rounded_rectangle((margin_x, bar_y, margin_x + 96, bar_y + 8), radius=4, fill=self.accent_rgb)

        # Draw headline
        curr_y = head_top
        for line in head_lines:
            bbox = draw.textbbox((0, 0), line, font=headline_font)
            draw.text((margin_x, curr_y - bbox[1]), line, font=headline_font, fill=self.text_rgb)
            curr_y += (bbox[3] - bbox[1]) + head_gap

        # Draw subheadline
        curr_y = sub_top
        for line in sub_lines:
            bbox = draw.textbbox((0, 0), line, font=sub_font)
            draw.text((margin_x, curr_y - bbox[1]), line, font=sub_font, fill=(216, 222, 233))
            curr_y += (bbox[3] - bbox[1]) + sub_gap

        return rgba.convert("RGB")

    def _render_carousel_slide(
        self,
        package: PostPackage,
        slide: CarouselSlide,
        hero: Image.Image | None,
        slide_num: int,
        total_slides: int,
        slide_visual: Image.Image | None = None,
    ) -> Image.Image:
        if hero is not None:
            bg = ImageOps.fit(hero, (CANVAS_W, CANVAS_H), method=Image.Resampling.LANCZOS)
            bg = bg.filter(ImageFilter.GaussianBlur(28))
            bg = ImageEnhance.Brightness(bg).enhance(0.28)
        else:
            bg = _build_fallback_background(self.bg_rgb, self.secondary_rgb)

        rgba = bg.convert("RGBA")
        # Deep editorial wash
        wash = Image.new("RGBA", (CANVAS_W, CANVAS_H), (*self.bg_rgb, 185))
        rgba = Image.alpha_composite(rgba, wash)
        draw = ImageDraw.Draw(rgba, "RGBA")

        margin_x = 68
        pill_font = _load_font(_BOLD_FONT_CANDIDATES, 24)

        # Top header
        _draw_pill(
            draw,
            (margin_x, 56),
            f"{self.brand.name}  |  {package.category_tag}",
            pill_font,
            fill=(30, 36, 54, 235),
            text_color=self.text_rgb,
        )
        _draw_pill(
            draw,
            (CANVAS_W - margin_x, 56),
            f"0{slide_num} / 0{total_slides}",
            pill_font,
            fill=(*self.accent_rgb, 240),
            text_color=(255, 255, 255),
            align_right=True,
        )

        if slide_visual is not None:
            card_top = 186
            card_bottom = CANVAS_H - 164
            card_rect = (margin_x, card_top, CANVAS_W - margin_x, card_bottom)
            draw.rounded_rectangle(
                card_rect,
                radius=32,
                fill=(21, 25, 38, 242),
                outline=(52, 62, 88, 220),
                width=2,
            )

            img_pad = 28
            img_x0 = margin_x + img_pad
            img_y0 = card_top + img_pad
            img_x1 = CANVAS_W - margin_x - img_pad
            img_y1 = img_y0 + 430
            _paste_rounded_image(rgba, slide_visual, (img_x0, img_y0, img_x1, img_y1), radius=22)
            draw = ImageDraw.Draw(rgba, "RGBA")
            draw.rounded_rectangle(
                (img_x0, img_y0, img_x1, img_y1),
                radius=22,
                outline=(70, 82, 114, 210),
                width=2,
            )
            _draw_pill(
                draw,
                (img_x0 + 18, img_y0 + 18),
                f"0{slide_num}",
                _load_font(_BOLD_FONT_CANDIDATES, 24),
                fill=(*self.accent_rgb, 240),
                text_color=(255, 255, 255),
                pad_x=18,
                pad_y=9,
            )

            inner_x = margin_x + 48
            inner_w = (CANVAS_W - margin_x * 2) - 96
            curr_y = img_y1 + 36

            title_font = _load_font(_BOLD_FONT_CANDIDATES, 46)
            title_lines = _wrap_text(draw, slide.title, title_font, inner_w)[:2]
            for line in title_lines:
                bbox = draw.textbbox((0, 0), line, font=title_font)
                draw.text((inner_x, curr_y - bbox[1]), line, font=title_font, fill=self.text_rgb)
                curr_y += (bbox[3] - bbox[1]) + 12

            curr_y += 18
            draw.rounded_rectangle((inner_x, curr_y, inner_x + 88, curr_y + 6), radius=3, fill=self.secondary_rgb)
            curr_y += 32

            body_font = _load_font(_REGULAR_FONT_CANDIDATES, 32)
            body_lines = _wrap_text(draw, slide.body, body_font, inner_w)[:6]
            for line in body_lines:
                bbox = draw.textbbox((0, 0), line, font=body_font)
                draw.text((inner_x, curr_y - bbox[1]), line, font=body_font, fill=(216, 224, 236))
                curr_y += (bbox[3] - bbox[1]) + 16
        else:
            # Text-focused editorial card (when no feature image is available)
            card_top = 250
            card_bottom = CANVAS_H - 220
            card_rect = (margin_x, card_top, CANVAS_W - margin_x, card_bottom)
            draw.rounded_rectangle(
                card_rect,
                radius=32,
                fill=(21, 25, 38, 242),
                outline=(52, 62, 88, 220),
                width=2,
            )

            draw.rounded_rectangle(
                (margin_x, card_top + 56, margin_x + 10, card_top + 176),
                radius=5,
                fill=self.accent_rgb,
            )

            inner_x = margin_x + 56
            inner_w = (CANVAS_W - margin_x * 2) - 112

            num_font = _load_font(_BOLD_FONT_CANDIDATES, 104)
            draw.text((inner_x, card_top + 48), f"0{slide_num}", font=num_font, fill=(*self.accent_rgb, 120))

            title_font = _load_font(_BOLD_FONT_CANDIDATES, 54)
            title_lines = _wrap_text(draw, slide.title, title_font, inner_w)[:3]
            curr_y = card_top + 205
            for line in title_lines:
                bbox = draw.textbbox((0, 0), line, font=title_font)
                draw.text((inner_x, curr_y - bbox[1]), line, font=title_font, fill=self.text_rgb)
                curr_y += (bbox[3] - bbox[1]) + 16

            curr_y += 26
            draw.rounded_rectangle((inner_x, curr_y, inner_x + 96, curr_y + 7), radius=4, fill=self.secondary_rgb)
            curr_y += 46

            body_font = _load_font(_REGULAR_FONT_CANDIDATES, 38)
            body_lines = _wrap_text(draw, slide.body, body_font, inner_w)[:9]
            for line in body_lines:
                bbox = draw.textbbox((0, 0), line, font=body_font)
                draw.text((inner_x, curr_y - bbox[1]), line, font=body_font, fill=(216, 224, 236))
                curr_y += (bbox[3] - bbox[1]) + 22

        # Footer
        footer_y = CANVAS_H - 96
        footer_font = _load_font(_BOLD_FONT_CANDIDATES, 22)
        draw.text((margin_x, footer_y + 10), self.brand.cta_footer, font=footer_font, fill=self.muted_rgb)
        right_label = "SWIPE  >" if slide_num < total_slides else "SAVE & SHARE"
        _draw_pill(
            draw,
            (CANVAS_W - margin_x, footer_y - 2),
            right_label,
            footer_font,
            fill=(30, 36, 54, 235),
            text_color=self.text_rgb,
            pad_x=22,
            pad_y=10,
            align_right=True,
        )

        return rgba.convert("RGB")

    def render_post(self, package: PostPackage, output_dir: Path, slug: str = "") -> list[Path]:
        """Render all JPEG slides for the post package and return their file paths."""
        output_dir.mkdir(parents=True, exist_ok=True)
        hero = _download_hero_image(package.article.image_url, referer_url=package.article.url)

        is_carousel = package.post_format == "carousel" and len(package.slides) > 0
        total_slides = 1 + len(package.slides) if is_carousel else 1
        prefix = f"{slug}_" if slug else ""

        saved_paths: list[Path] = []
        cover_img = self._render_cover_slide(package, hero, total_slides=total_slides)
        cover_path = output_dir / f"{prefix}slide_01.jpg"
        cover_img.save(cover_path, format="JPEG", quality=95, optimize=True)
        saved_paths.append(cover_path)

        if is_carousel:
            for idx, slide in enumerate(package.slides, start=2):
                slide_visual = (
                    _download_hero_image(slide.image_url, referer_url=package.article.url)
                    if slide.image_url
                    else None
                )
                slide_img = self._render_carousel_slide(
                    package=package,
                    slide=slide,
                    hero=hero,
                    slide_num=idx,
                    total_slides=total_slides,
                    slide_visual=slide_visual,
                )
                slide_path = output_dir / f"{prefix}slide_{idx:02d}.jpg"
                slide_img.save(slide_path, format="JPEG", quality=95, optimize=True)
                saved_paths.append(slide_path)

        return saved_paths
