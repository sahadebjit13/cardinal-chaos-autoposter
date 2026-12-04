"""Gemini-powered AI agents for news selection and Instagram content creation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from typing import Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.config import AIConfig, BrandConfig, PostingConfig
from src.news_fetcher import NewsArticle, fetch_article_text

logger = logging.getLogger(__name__)


@dataclass
class CarouselSlide:
    title: str
    body: str


@dataclass
class PostPackage:
    article: NewsArticle
    post_format: Literal["single", "carousel"]
    category_tag: str
    headline: str
    subheadline: str
    slides: list[CarouselSlide] = field(default_factory=list)
    caption: str = ""
    hashtags: list[str] = field(default_factory=list)

    @property
    def full_caption(self) -> str:
        tags = " ".join(
            tag if tag.startswith("#") else f"#{tag.lstrip('#')}"
            for tag in self.hashtags
        )
        parts = [self.caption.strip()]
        parts.append(f"Source: {self.article.source}")
        if tags:
            parts.append(tags)
        return "\n\n".join(p for p in parts if p)


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class GamingNewsAgent:
    """Two-stage Gemini agent: Editor selector + Instagram visual copywriter."""

    def __init__(self, ai_config: AIConfig, brand_config: BrandConfig, posting_config: PostingConfig):
        self.ai_config = ai_config
        self.brand_config = brand_config
        self.posting_config = posting_config
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your environment or GitHub Secrets."
            )
        self.client = genai.Client(api_key=api_key)

    def _call_json(self, prompt: str) -> dict:
        fallback_models = [
            self.ai_config.model,
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-3.7-flash",
        ]
        # Deduplicate preserving order
        models_to_try = list(dict.fromkeys(fallback_models))
        last_exc: Exception | None = None

        for model_name in models_to_try:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=self.ai_config.temperature,
                        response_mime_type="application/json",
                    ),
                )
                raw = response.text or "{}"
                return json.loads(_strip_json_fences(raw))
            except genai_errors.APIError as exc:
                last_exc = exc
                if exc.code in (429, 500, 503, 504):
                    logger.warning(
                        "Model %s returned %s; trying next fallback model...",
                        model_name,
                        exc.code,
                    )
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def select_best_story(self, candidates: list[NewsArticle]) -> NewsArticle | None:
        """Select the single most newsworthy gaming story for Instagram."""
        if not candidates:
            return None

        shortlist = candidates[: self.ai_config.max_candidates_to_evaluate]
        items_text = "\n".join(
            f"[{idx}] Source: {art.source} | Title: {art.title} | Summary: {art.summary[:220]}"
            for idx, art in enumerate(shortlist)
        )

        prompt = f"""You are the Lead Gaming News Editor for {self.brand_config.name} ({self.brand_config.handle}), an Instagram gaming news page.

Review the candidate articles below and select the SINGLE best story to post right now.
Criteria:
- PRIORITIZE: Major game announcements, trailers, release dates, big studio/industry news, major patch/DLC updates, hardware/console news, viral gaming stories.
- REJECT: Deal roundups, shopping guides, Wordle/Connections hints, "How to" walkthroughs, hardware review promos, minor indie promos unless viral, or clickbait fluff.
- If NONE of the articles are strong Instagram-worthy gaming news, return selected_index as -1.

Candidates:
{items_text}

Return strict JSON:
{{
  "selected_index": <integer index or -1>,
  "reason": "<brief 1-sentence editorial rationale>"
}}"""

        result = self._call_json(prompt)
        idx = int(result.get("selected_index", -1))
        logger.info("Editor agent choice: index=%s reason=%s", idx, result.get("reason", ""))
        if 0 <= idx < len(shortlist):
            return shortlist[idx]
        return None

    def generate_post_package(
        self,
        article: NewsArticle,
        forced_format: Literal["single", "carousel"] | None = None,
    ) -> PostPackage:
        """Create the visual headline, optional carousel slides, and Instagram caption."""
        article_body = fetch_article_text(article.url)
        context = article_body or article.summary or article.title

        preferred = forced_format or self.posting_config.preferred_format
        format_instruction = (
            f'You MUST set "post_format" to "{preferred}".'
            if preferred in ("single", "carousel")
            else (
                'Choose "carousel" if the story has multiple important details, facts, or patch highlights '
                '(great for 3 summary slides), or "single" for a quick breaking announcement or single-fact update.'
            )
        )

        prompt = f"""You are a viral Instagram gaming content strategist for {self.brand_config.name} ({self.brand_config.handle}).
Tone: {self.ai_config.tone}.

Source: {article.source}
Original Headline: {article.title}
Article Context:
{context}

Task: Turn this gaming news story into an Instagram post package.
Format rule: {format_instruction}

Strict design & copy rules:
1. "category_tag": 1-2 uppercase words like "BREAKING", "NEW TRAILER", "RELEASE DATE", "PATCH NOTES", "INDUSTRY", "RUMOR", "ESPORTS", "HARDWARE".
2. "headline": Punchy 6-12 words for the cover image. Must fit cleanly on a visual graphic without wrapping endlessly. No quotes unless quoting someone.
3. "subheadline": 8-14 words giving the key hook or context for the cover image.
4. "slides": If "post_format" is "carousel", provide 2 or 3 slides (array of {{"title": "...", "body": "..."}}). Each slide title should be 3-6 words, and body 18-32 crisp words summarizing real facts from the article. If "single", return [].
5. "caption": Engaging Instagram caption (40-90 words):
   - Line 1: Scroll-stopping hook.
   - Body: 1-2 short readable paragraphs summarizing what gamers need to know.
   - End with a question CTA to drive comments (e.g., "Are you hyped for this or skipping?").
   - Do NOT invent unverified facts or put raw URLs in the caption (Instagram captions don't hyperlink URLs).
6. "hashtags": Exactly {self.ai_config.include_hashtags_count} relevant gaming hashtags (without # or with #, e.g. "#GamingNews").

Return strict JSON matching:
{{
  "post_format": "single" or "carousel",
  "category_tag": "STRING",
  "headline": "STRING",
  "subheadline": "STRING",
  "slides": [{{"title": "STRING", "body": "STRING"}}],
  "caption": "STRING",
  "hashtags": ["STRING"]
}}"""

        data = self._call_json(prompt)
        fmt = data.get("post_format", "single")
        if preferred in ("single", "carousel"):
            fmt = preferred
        elif fmt not in ("single", "carousel"):
            fmt = "single"

        raw_slides = data.get("slides") or []
        slides = [
            CarouselSlide(
                title=str(s.get("title", "")).strip(),
                body=str(s.get("body", "")).strip(),
            )
            for s in raw_slides[:3]
            if s.get("title") and s.get("body")
        ]
        if fmt == "carousel" and not slides:
            fmt = "single"

        return PostPackage(
            article=article,
            post_format=fmt,  # type: ignore[arg-type]
            category_tag=str(data.get("category_tag", "GAMING NEWS")).upper()[:22],
            headline=str(data.get("headline", article.title)).strip(),
            subheadline=str(data.get("subheadline", "")).strip(),
            slides=slides if fmt == "carousel" else [],
            caption=str(data.get("caption", article.summary)).strip(),
            hashtags=[str(t).strip() for t in (data.get("hashtags") or [])],
        )


def build_mock_package(
    article: NewsArticle,
    forced_format: Literal["single", "carousel"] | None = None,
) -> PostPackage:
    """Deterministic fallback package for offline dry-run rendering tests without an API key."""
    fmt: Literal["single", "carousel"] = forced_format or "carousel"
    slides = (
        [
            CarouselSlide(
                title="What Just Happened",
                body=article.summary[:170] or "Major update announced today across multiple platforms.",
            ),
            CarouselSlide(
                title="Why Players Care",
                body="Expect fresh gameplay details, community reactions, and upcoming roadmap milestones soon.",
            ),
        ]
        if fmt == "carousel"
        else []
    )
    return PostPackage(
        article=article,
        post_format=fmt,
        category_tag="GAMING NEWS",
        headline=article.title[:85],
        subheadline=f"Reported by {article.source} — here is everything you need to know.",
        slides=slides,
        caption=f"{article.title}\n\n{article.summary[:220]}\n\nWhat do you think about this update?",
        hashtags=["#GamingNews", "#Gamers", "#VideoGames", "#PlayStation", "#Xbox", "#PCGaming"],
    )
