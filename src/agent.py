"""Gemini-powered AI agents for news selection and Instagram content creation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
import re
from typing import Literal

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.config import AIConfig, BrandConfig, PostingConfig
from src.news_fetcher import NewsArticle, _search_valorant_image, fetch_article_details, search_feature_image

logger = logging.getLogger(__name__)

_ENTITY_STOPWORDS = {
    "so", "the", "this", "that", "they", "it", "is", "are", "was", "were", "can", "could",
    "would", "should", "will", "just", "now", "here", "there", "but", "and", "or", "if",
    "in", "on", "at", "for", "from", "with", "about", "after", "before", "why", "what",
    "who", "how", "when", "drop", "let", "your", "our", "their", "his", "her", "its",
    "valorant", "riot", "games", "vct", "gaming", "esports", "news", "update", "patch",
    "red", "bull", "home", "ground", "players", "fans", "massive", "huge", "new",
}


def _find_entity_image_from_text(text: str, used_urls: set[str]) -> str | None:
    """Extract Valorant agents or capitalized player/org names from beat text and find their photo."""
    agent_hit = _search_valorant_image(text, exclude_urls=used_urls, include_maps=False)
    if agent_hit and agent_hit not in used_urls:
        used_urls.add(agent_hit)
        return agent_hit

    candidates: list[str] = []
    for tok in re.findall(r"\b[A-Z][A-Za-z0-9']{1,}\b", text):
        if tok.lower() in _ENTITY_STOPWORDS:
            continue
        if tok not in candidates:
            candidates.append(tok)

    for entity in candidates[:5]:
        found = search_feature_image(entity, exclude_urls=used_urls)
        if found and found not in used_urls:
            used_urls.add(found)
            return found
    return None


@dataclass
class CarouselSlide:
    title: str
    body: str
    image_url: str | None = None


@dataclass
class ReelBeat:
    on_screen_title: str
    narration: str
    highlight_tag: str = "VALORANT"
    image_url: str | None = None


@dataclass
class PostPackage:
    article: NewsArticle
    post_format: Literal["single", "carousel", "reel"]
    category_tag: str
    headline: str
    subheadline: str
    slides: list[CarouselSlide] = field(default_factory=list)
    reel_beats: list[ReelBeat] = field(default_factory=list)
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
        self.client = genai.Client(
            api_key=api_key,
            http_options={
                "timeout": 35000,
                "retry_options": {"attempts": 2},
            },
        )

    def _call_json(self, prompt: str) -> dict:
        fallback_models = [
            self.ai_config.model,
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
            "gemini-3.1-flash-lite",
            "gemini-4-argon",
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

    def select_best_story(
        self,
        candidates: list[NewsArticle],
        recent_titles: list[str] | None = None,
    ) -> NewsArticle | None:
        """Select the single best niche story while rejecting semantic duplicates."""
        if not candidates:
            return None

        niche_keywords = ("valorant", "vct", "riot", "clove", "jett", "reyna", "tenz", "aspas")

        def _is_valorant_niche(art: NewsArticle) -> bool:
            blob = f"{art.source} {art.title} {art.summary}".lower()
            return any(kw in blob for kw in niche_keywords)

        prioritized = sorted(candidates, key=lambda a: (0 if _is_valorant_niche(a) else 1))
        shortlist = prioritized[: self.ai_config.max_candidates_to_evaluate]
        items_text = "\n".join(
            f"[{idx}] Source: {art.source} | Title: {art.title} | Summary: {art.summary[:220]}"
            for idx, art in enumerate(shortlist)
        )
        recent_block = (
            "\n".join(f"- {t}" for t in recent_titles[-15:])
            if recent_titles
            else "None yet."
        )

        prompt = f"""You are the Lead Gaming Content Editor for {self.brand_config.name} ({self.brand_config.handle}), an Instagram Reels gaming channel focused on Valorant & competitive FPS drama.

Niche Priority:
{self.ai_config.niche_focus}

Review the candidate articles below and select the SINGLE story with the highest Reel engagement & debate potential.
Strict Rules:
- VALORANT FIRST: If ANY unseen Valorant controversy, community backlash, Riot nerfs/buffs, VCT pro drama, ranked/smurf/cheater debate, or skin bundle reaction is in the candidates, you MUST pick a Valorant story over general gaming news.
- SECONDARY FALLBACK (only if no strong Valorant story is available): Viral Counter-Strike 2, GTA 6, Fortnite, or competitive FPS drama.
- REJECT DUPLICATES: Do NOT pick any candidate covering the same news event, quote, or record as any recently posted story below, even if worded differently.
- REJECT FILLER: Deal roundups, monitor/hardware buying guides, Wordle hints, walkthroughs, or niche console/JRPG announcements.
- If NONE of the candidates fit the niche or quality bar, return selected_index as -1.

Recently Posted Stories (DO NOT REPEAT):
{recent_block}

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

    @staticmethod
    def _resolve_visual_url(
        raw_item: dict,
        article_images: list,
        used_urls: set[str],
        fallback_query: str = "",
    ) -> str | None:
        raw_idx = raw_item.get("article_image_index")
        if isinstance(raw_idx, int) and 0 <= raw_idx < len(article_images):
            candidate = article_images[raw_idx].url
            if candidate not in used_urls:
                used_urls.add(candidate)
                return candidate

        query = str(raw_item.get("image_query") or "").strip() or fallback_query
        if query:
            found = search_feature_image(query, exclude_urls=used_urls)
            if found and found not in used_urls:
                used_urls.add(found)
                return found
        return None

    def generate_reel_package(self, article: NewsArticle) -> PostPackage:
        """Create a 4-beat viral short-form Reel script + SEO caption for Valorant/FPS news."""
        details = fetch_article_details(article.url, hero_image_url=article.image_url)
        context = details.text or article.summary or article.title

        if not article.image_url:
            article.image_url = details.images[0].url if details.images else search_feature_image(article.title)

        images_section = (
            "\n".join(
                f"[{idx}] caption: {img.caption or 'Article screenshot'} | url: {img.url}"
                for idx, img in enumerate(details.images)
            )
            if details.images
            else "None available in article."
        )

        prompt = f"""You are a viral short-form gaming Reels scriptwriter for {self.brand_config.name} ({self.brand_config.handle}).
Tone: {self.ai_config.tone}.
Niche: {self.ai_config.niche_focus}

Source: {article.source}
Original Headline: {article.title}
Article Context:
{context}

Article Feature Images Available:
{images_section}

Task: Write a tight, natural 14-18 second Instagram Reel script broken into EXACTLY 4 beats (total spoken narration MUST be 38-52 words) plus an SEO-optimized Reels caption.

CRITICAL VOICE NATURALNESS RULES:
- Write like a real gamer casually telling a friend on Discord — use contractions ("it's", "they're", "didn't", "you're"), everyday words, and natural sentence flow across beats 1 to 4.
- NEVER use stiff AI/promo buzzwords ("absolute legends", "losing their minds", "lore drop", "buckle up", "in a stunning turn of events", "changes everything").
- Keep all 4 "narration" lines connected as one smooth conversational thought with zero awkward gaps.

Beat Structure:
- Beat 1 (Hook, 2-3s): Immediate conversational hook (e.g., "So Riot just quietly dropped a teaser nobody expected.", "Valorant players are actually mad about this update.").
- Beat 2 (What Happened, 4-5s): Simple, concrete facts of what happened.
- Beat 3 (Why It Matters / Reaction, 4-5s): What players or pros are saying right now.
- Beat 4 (Debate CTA, 2-3s): Quick casual question to spark comments (e.g., "Would you watch that or skip it? Let me know.").

Rules for each beat in "beats":
- "highlight_tag": 1-2 uppercase words (e.g. "CONTROVERSY", "RIOT DRAMA", "THE FALLOUT", "YOUR TAKE?").
- "on_screen_title": 3-6 punchy words shown big on screen (no quotes).
- "narration": Crisp natural spoken line (8-20 words). No emojis, no hashtags, no URLs.
- "article_image_index": integer index from "Article Feature Images Available" matching this beat, or null.
- "image_query": Exact subject for the top frame of THIS beat if article_image_index is null. Be specific — NEVER write generic queries like "Valorant VCT", "Valorant", or "Valorant news":
  * If talking about a Valorant agent (e.g. Clove, Jett, Waylay, Tejo, Reyna, Omen), write just the agent name (e.g. "Clove", "Waylay").
  * If talking about a pro player, streamer, caster, or personality (e.g. TenZ, Kyedae, SicK, Aspas, Tarik, FNS), write ONLY that person's name (e.g. "Kyedae", "TenZ", "SicK").
  * If talking about an esports team/org or company (e.g. NRG, ENVY, Sentinels, Riot Games), write that org's name (e.g. "NRG", "ENVY", "Sentinels").
  * If talking about a specific skin bundle, weapon, or map (e.g. Kuronami, Vandal, Ascent), write that exact name.

Rules for SEO "caption" & "hashtags":
- "category_tag": 1-2 uppercase words ("VALORANT DRAMA", "CONTROVERSY", "PATCH NOTES", "VCT DRAMA", "GAMING NEWS").
- "headline": 6-10 word hook headline.
- "subheadline": 8-12 word subtitle.
- "caption": 55-85 words front-loaded with searchable Instagram SEO keywords (game title, agent/map names, topic) + ends with a debate question CTA.
- "hashtags": Exactly {self.ai_config.include_hashtags_count} targeted SEO hashtags mixing high-volume & niche tags (e.g. "#Valorant", "#ValorantClips", "#ValorantDrama", "#ValorantCommunity", "#RiotGames", "#GamingReels").

Return strict JSON:
{{
  "category_tag": "STRING",
  "headline": "STRING",
  "subheadline": "STRING",
  "beats": [
    {{"highlight_tag": "STRING", "on_screen_title": "STRING", "narration": "STRING", "article_image_index": null, "image_query": "STRING"}}
  ],
  "caption": "STRING",
  "hashtags": ["STRING"]
}}"""

        data = self._call_json(prompt)
        used_urls: set[str] = set()
        beats: list[ReelBeat] = []
        for idx, raw_beat in enumerate((data.get("beats") or [])[:4]):
            title = str(raw_beat.get("on_screen_title", "")).strip()
            narration = str(raw_beat.get("narration", "")).strip()
            if not (title and narration):
                continue
            img_url = self._resolve_visual_url(
                raw_beat,
                details.images,
                used_urls,
            )
            if img_url is None:
                img_url = _find_entity_image_from_text(f"{title} {narration}", used_urls)
            if img_url is None and idx == 0:
                img_url = _find_entity_image_from_text(article.title, used_urls)
            if img_url is None and article.image_url and article.image_url not in used_urls:
                img_url = article.image_url
                used_urls.add(article.image_url)
            beats.append(
                ReelBeat(
                    on_screen_title=title,
                    narration=narration,
                    highlight_tag=str(raw_beat.get("highlight_tag", "VALORANT")).upper()[:20],
                    image_url=img_url,
                )
            )

        return PostPackage(
            article=article,
            post_format="reel",
            category_tag=str(data.get("category_tag", "VALORANT NEWS")).upper()[:22],
            headline=str(data.get("headline", article.title)).strip(),
            subheadline=str(data.get("subheadline", "")).strip(),
            reel_beats=beats,
            caption=str(data.get("caption", article.summary)).strip(),
            hashtags=[str(t).strip() for t in (data.get("hashtags") or [])],
        )

    def generate_post_package(
        self,
        article: NewsArticle,
        forced_format: Literal["single", "carousel", "reel"] | None = None,
    ) -> PostPackage:
        """Create the visual headline, optional carousel slides or Reel beats, and caption."""
        preferred = forced_format or self.posting_config.preferred_format
        if preferred == "reel":
            return self.generate_reel_package(article)

        details = fetch_article_details(article.url, hero_image_url=article.image_url)
        context = details.text or article.summary or article.title

        images_section = (
            "\n".join(
                f"[{idx}] caption: {img.caption or 'Article screenshot'} | url: {img.url}"
                for idx, img in enumerate(details.images)
            )
            if details.images
            else "None available in article."
        )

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

Article Feature Images Available:
{images_section}

Task: Turn this gaming news story into an Instagram post package.
Format rule: {format_instruction}

Strict design & copy rules:
1. "category_tag": 1-2 uppercase words like "BREAKING", "NEW TRAILER", "RELEASE DATE", "PATCH NOTES", "INDUSTRY", "RUMOR", "ESPORTS", "HARDWARE".
2. "headline": Punchy 6-12 words for the cover image. Must fit cleanly on a visual graphic without wrapping endlessly. No quotes unless quoting someone.
3. "subheadline": 8-14 words giving the key hook or context for the cover image.
4. "slides": If "post_format" is "carousel", provide 2 or 3 slides. Each slide object has:
   - "title": 3-6 words
   - "body": 18-32 crisp words summarizing real facts from the article
   - "article_image_index": integer index from "Article Feature Images Available" above if an image matches this slide's feature/topic, otherwise null (do not reuse the same index across slides).
   - "image_query": if "article_image_index" is null and the slide specifically discusses a concrete game, character, studio, or hardware (e.g. "Baldur's Gate 3", "PlayStation 5 Pro", "Unreal Engine 5"), provide a short 2-4 word search name; otherwise "".
   If "post_format" is "single", return [].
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
  "slides": [{{"title": "STRING", "body": "STRING", "article_image_index": null, "image_query": "STRING"}}],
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
        used_urls: set[str] = {article.image_url} if article.image_url else set()
        slides: list[CarouselSlide] = []

        for s in raw_slides[:3]:
            title = str(s.get("title", "")).strip()
            body = str(s.get("body", "")).strip()
            if not (title and body):
                continue

            slide_img_url = self._resolve_visual_url(s, details.images, used_urls)
            slides.append(CarouselSlide(title=title, body=body, image_url=slide_img_url))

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

    def draft_comment_replies(self, comments: list[dict]) -> dict[str, str]:
        """Draft short, natural creator replies keyed by comment_id."""
        if not comments:
            return {}

        replies_by_id: dict[str, str] = {}
        chunk_size = 15
        for start in range(0, len(comments), chunk_size):
            batch = comments[start : start + chunk_size]
            items_json = json.dumps(
                [
                    {
                        "comment_id": str(c["comment_id"]),
                        "platform": c.get("platform", ""),
                        "post_title": c.get("post_title", ""),
                        "post_context": str(c.get("post_context", ""))[:260],
                        "author": c.get("author", "viewer"),
                        "comment_text": c.get("text", ""),
                        "existing_other_replies": c.get("other_replies", [])[:2],
                    }
                    for c in batch
                ],
                indent=2,
            )
            prompt = f"""You run the gaming Shorts/Reels channel {self.brand_config.name} ({self.brand_config.handle}), covering Valorant drama, VCT roster moves, patches, and competitive FPS news.

Write a natural, genuine reply from the creator account to EVERY comment below.

Rules:
- Keep every reply short (6-20 words), casual, like a real Valorant player/creator replying in comments.
- Match the vibe: banter back on memes/jokes (e.g. Clove/Chamber nerfs), discuss VCT roster takes (nAts, Team Liquid, Fnatic, minny/marteen), answer honest questions directly, appreciate hype/compliments.
- If a comment discusses real-world serious/sensitive topics (legal/safety threats like SicK/Kyedae), stay respectful, calm, and factual—never joke.
- Avoid generic bot replies ("Thanks for sharing!", "Interesting point!") and never invent fake patch notes. If a user asks about something not mentioned (e.g. Neon nerfs on a Vanguard ban video), acknowledge politely or mention the video was on Vanguard bans unless noted.
- If a viewer isn't speaking English, match their language naturally.

Comments:
{items_json}

Return strict JSON:
{{
  "replies": [
    {{"comment_id": "STRING", "reply": "STRING"}}
  ]
}}"""
            data = self._call_json(prompt)
            for item in data.get("replies") or []:
                cid = str(item.get("comment_id") or "").strip()
                rep = " ".join(str(item.get("reply") or "").strip().split())
                if cid and rep:
                    replies_by_id[cid] = rep
        return replies_by_id


def build_mock_package(
    article: NewsArticle,
    forced_format: Literal["single", "carousel", "reel"] | None = None,
) -> PostPackage:
    """Deterministic fallback package for offline dry-run rendering tests without an API key."""
    fmt: Literal["single", "carousel", "reel"] = forced_format or "reel"
    if fmt == "reel":
        return PostPackage(
            article=article,
            post_format="reel",
            category_tag="VALORANT DRAMA",
            headline=article.title[:75],
            subheadline=f"Via {article.source} — community reactions are heating up.",
            reel_beats=[
                ReelBeat(
                    on_screen_title="RIOT SPARKS BACKLASH",
                    narration="Valorant players are calling out this unexpected new update right now.",
                    highlight_tag="CONTROVERSY",
                    image_url=article.image_url,
                ),
                ReelBeat(
                    on_screen_title="WHAT ACTUALLY CHANGED",
                    narration=(article.summary[:140] or "Major changes were just announced across ranked and competitive play."),
                    highlight_tag="THE FACTS",
                    image_url=article.image_url,
                ),
                ReelBeat(
                    on_screen_title="W OR L MOVE?",
                    narration="Would you defend Riot on this or is it a massive L? Comment below!",
                    highlight_tag="YOUR TAKE?",
                    image_url=article.image_url,
                ),
            ],
            caption=f"{article.title}\n\n{article.summary[:220]}\n\nW or L move? Drop your take below!",
            hashtags=["#Valorant", "#ValorantEdit", "#ValorantDrama", "#ValorantCommunity", "#RiotGames", "#GamingReels"],
        )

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
