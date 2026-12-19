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
    "americas", "emea", "pacific", "china", "masters", "champions", "tournament", "stage",
    "people", "emergency", "sub", "kickoff", "lcq", "roster", "upgrade", "impact",
    "saved", "chaos", "lobby", "run", "free", "clout", "dropping", "world", "champion",
    "predictions", "qualify", "last", "minute", "matches", "join", "joins", "joined",
}


def _find_entity_image_from_text(text: str, used_urls: set[str]) -> str | None:
    """Extract Valorant agents or real mixed-case player/org names from narration text."""
    agent_hit = _search_valorant_image(text, exclude_urls=used_urls, include_maps=False)
    if agent_hit and agent_hit not in used_urls:
        used_urls.add(agent_hit)
        return agent_hit

    candidates: list[str] = []
    for tok in re.findall(r"\b[A-Z][A-Za-z0-9']{1,}\b", text):
        if tok.lower() in _ENTITY_STOPWORDS:
            continue
        # Ignore shouting ALL-CAPS non-acronym words (>5 chars) so UI headers never look like player tags
        if tok.isupper() and len(tok) > 5:
            continue
        if tok not in candidates:
            candidates.append(tok)

    for entity in candidates[:5]:
        found = search_feature_image(entity, exclude_urls=used_urls, allow_steam=False)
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
    yt_title: str = ""
    debate_question: str = ""
    series_format: str = "news_drama"
    hook_score: int | None = None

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


def choose_next_series_format(recent_formats: list[str], has_qa_question: bool = False) -> str:
    """Rotate content formats to avoid repetitive templated uploads."""
    last = recent_formats[-1] if recent_formats else ""
    recent_tail = recent_formats[-3:]
    if has_qa_question and "comment_qa" not in recent_tail:
        return "comment_qa"
    if last == "news_drama" and "myth_vs_fact" not in recent_formats[-2:]:
        return "myth_vs_fact"
    return "news_drama"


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
        allow_steam: bool = True,
    ) -> str | None:
        raw_idx = raw_item.get("article_image_index")
        if isinstance(raw_idx, int) and 0 <= raw_idx < len(article_images):
            candidate = article_images[raw_idx].url
            if candidate not in used_urls:
                used_urls.add(candidate)
                return candidate

        query = str(raw_item.get("image_query") or "").strip() or fallback_query
        if query:
            found = search_feature_image(query, exclude_urls=used_urls, allow_steam=allow_steam, require_gaming=True)
            if found and found not in used_urls:
                used_urls.add(found)
                return found
        return None

    def _format_winners_section(self, top_performers: list | None) -> str:
        if not top_performers:
            return ""
        lines = []
        for rec in top_performers[:3]:
            title = getattr(rec, "headline", "") or getattr(rec, "title", "")
            views = int(getattr(rec, "yt_views", 0)) + int(getattr(rec, "ig_views", 0))
            fmt = getattr(rec, "series_format", "news_drama")
            if title:
                lines.append(f"- [{fmt}] {title} ({views} views)")
        if not lines:
            return ""
        return "\nTop-performing hooks on this channel (emulate this pacing & curiosity):\n" + "\n".join(lines) + "\n"

    def _review_and_sharpen_reel_package(
        self,
        package: PostPackage,
        source_context: str,
        min_hook_score: int = 8,
    ) -> PostPackage:
        """Fact-check claims against source context and score Beat 1 hook 1-10 (rewriting if < min_hook_score)."""
        if not package.reel_beats:
            return package
        beats_json = json.dumps(
            [
                {
                    "idx": i,
                    "highlight_tag": b.highlight_tag,
                    "on_screen_title": b.on_screen_title,
                    "narration": b.narration,
                }
                for i, b in enumerate(package.reel_beats)
            ],
            indent=2,
        )
        prompt = f"""You are a Senior YouTube Shorts Retention Editor & Fact-Checker for {self.brand_config.name}.

Verified Source Facts:
{source_context[:2000]}

Draft Script:
Headline: {package.headline}
YouTube Title: {package.yt_title or package.headline}
Beats:
{beats_json}

Tasks:
1. FACT CHECK: Fix any exaggerated or unsupported numbers, patch details, or team names in any beat narration using ONLY the Verified Source Facts above.
2. HOOK SCORE (1-10): Score Beat 0 ("0-3s") on clear promise, curiosity gap, and speed to value.
   If score < {min_hook_score}, rewrite Beat 0's "on_screen_title" (3-6 uppercase words) and "narration" (8-14 spoken words, casual Discord tone, benefit/stakes in first 3 seconds) so it hits {min_hook_score}+/10.
3. YOUTUBE SEARCH TITLE: Ensure "yt_title" is under 52 characters (no #Shorts suffix), front-loaded with exact searchable Valorant/FPS keywords.
4. DEBATE QUESTION: Write a punchy 1-sentence pinned/opening comment question for YouTube viewers.

Return strict JSON:
{{
  "hook_score": 8,
  "yt_title": "STRING",
  "debate_question": "STRING",
  "beats": [
    {{"idx": 0, "on_screen_title": "STRING", "narration": "STRING"}}
  ]
}}"""
        try:
            review = self._call_json(prompt)
            raw_score = review.get("hook_score")
            if isinstance(raw_score, (int, float)):
                package.hook_score = max(1, min(10, int(raw_score)))
            yt_t = " ".join(str(review.get("yt_title") or "").strip().split())
            if yt_t:
                package.yt_title = yt_t[:52].rstrip()
            dq = " ".join(str(review.get("debate_question") or "").strip().split())
            if dq:
                package.debate_question = dq[:280]
            for upd in review.get("beats") or []:
                idx = upd.get("idx")
                if isinstance(idx, int) and 0 <= idx < len(package.reel_beats):
                    new_title = str(upd.get("on_screen_title") or "").strip()
                    new_narr = str(upd.get("narration") or "").strip()
                    if new_title:
                        package.reel_beats[idx].on_screen_title = new_title
                    if new_narr:
                        package.reel_beats[idx].narration = new_narr
        except Exception as exc:
            logger.debug("Hook scorer / fact-check pass skipped: %s", exc)
        return package

    def generate_reel_package(
        self,
        article: NewsArticle,
        series_format: str = "news_drama",
        top_performers: list | None = None,
        enable_hook_scorer: bool = True,
        min_hook_score: int = 8,
    ) -> PostPackage:
        """Create a 4-5 beat viral short-form Reel script + SEO caption with rotating series angle."""
        details = fetch_article_details(article.url, hero_image_url=article.image_url)
        context = details.text or article.summary or article.title
        is_valorant_story = any(
            k in f"{article.title} {article.source} {context[:400]}".lower()
            for k in ("valorant", "vct", "riot")
        )

        if not article.image_url:
            article.image_url = (
                details.images[0].url
                if details.images
                else search_feature_image(article.title, allow_steam=not is_valorant_story, require_gaming=True)
            )

        images_section = (
            "\n".join(
                f"[{idx}] caption: {img.caption or 'Article screenshot'} | url: {img.url}"
                for idx, img in enumerate(details.images)
            )
            if details.images
            else "None available in article."
        )

        winners_block = self._format_winners_section(top_performers)
        angle_instructions = (
            "- SERIES FORMAT = MYTH VS FACT / HOT TAKE: Frame Beat 1 as a common misconception or bold ranked claim from this news, break down what's actually true in Beats 2-3, give your own sharp creator opinion in Beat 4, and end with a debate CTA in Beat 5."
            if series_format == "myth_vs_fact"
            else "- SERIES FORMAT = NEWS DRAMA + CREATOR TAKE: Beat 1 (Hook, 0-3s) immediate curiosity hook; Beat 2-3 fast concrete facts split across 3-4s cuts; Beat 4 YOUR honest creator opinion/take (adds original value, never robotic summary); Beat 5 quick debate CTA."
        )

        prompt = f"""You are a viral short-form gaming Reels scriptwriter for {self.brand_config.name} ({self.brand_config.handle}).
Tone: {self.ai_config.tone}.
Niche: {self.ai_config.niche_focus}
{winners_block}
Source: {article.source}
Original Headline: {article.title}
Article Context:
{context}

Article Feature Images Available:
{images_section}

Task: Write a tight, fast-paced 15-20 second Instagram Reel / YouTube Short broken into 5 crisp beats (so visuals switch every ~3-4 seconds; total spoken narration MUST be 42-58 words) plus SEO captions.

CRITICAL VOICE & ANTI-TEMPLATE RULES:
- Write like a real gamer casually telling a friend on Discord — use contractions ("it's", "they're", "didn't", "you're"), everyday words, and natural sentence flow across all beats.
- NEVER use stiff AI/promo buzzwords ("absolute legends", "losing their minds", "lore drop", "buckle up", "in a stunning turn of events", "changes everything").
- Include original gamer commentary / personal perspective grounded in the facts (never just paraphrase a dry press release).
- Keep all "narration" lines connected as one smooth conversational thought with zero awkward gaps.
{angle_instructions}

Rules for each beat in "beats" (5 beats preferred, minimum 4):
- "highlight_tag": 1-2 uppercase words (e.g. "MYTH VS FACT", "RIOT DRAMA", "MY TAKE", "YOUR CALL?").
- "on_screen_title": 3-6 punchy words shown big on screen (no quotes).
- "narration": Crisp natural spoken line (7-16 words). No emojis, no hashtags, no URLs.
- "article_image_index": integer index from "Article Feature Images Available" matching this beat, or null.
- "image_query": Exact subject for the top frame of THIS beat if article_image_index is null.
  * ONLY use players, agents, teams, maps, or bundles ACTUALLY named in THIS story (never copy unrelated examples like Sentinels or Vandal unless this story is about them).
  * If talking about a Valorant agent in the story, write just the agent name (e.g. "Clove", "Waylay").
  * If talking about a pro player, streamer, caster, or personality in the story, write ONLY their name (e.g. "Saadhak", "TenZ", "Kyedae").
  * If talking about an esports team/org in the story, write that org's name (e.g. "NRG", "YFP", "Team Liquid").
  * If a beat (like opinion/CTA) doesn't introduce a new entity, reuse the main player, team, or Valorant agent from Beat 1/Beat 2 so we never pull off-topic photos.

Rules for SEO titles, "debate_question", "caption" & "hashtags":
- "category_tag": 1-2 uppercase words ("MYTH VS FACT", "VALORANT DRAMA", "PATCH NOTES", "VCT DRAMA", "HOT TAKE").
- "headline": 6-10 word hook headline.
- "yt_title": Under 52 characters (no #Shorts), front-loaded with the exact phrase players search on YouTube (e.g. "Valorant Neon Nerfs Explained").
- "subheadline": 8-12 word subtitle.
- "debate_question": 1 punchy question to post as the opening/pinned comment on YouTube.
- "caption": 55-85 words front-loaded with searchable Instagram SEO keywords + ends with a debate question CTA.
- "hashtags": Exactly {self.ai_config.include_hashtags_count} targeted SEO hashtags mixing high-volume & niche tags.

Return strict JSON:
{{
  "category_tag": "STRING",
  "headline": "STRING",
  "yt_title": "STRING",
  "subheadline": "STRING",
  "debate_question": "STRING",
  "beats": [
    {{"highlight_tag": "STRING", "on_screen_title": "STRING", "narration": "STRING", "article_image_index": null, "image_query": "STRING"}}
  ],
  "caption": "STRING",
  "hashtags": ["STRING"]
}}"""

        data = self._call_json(prompt)
        used_urls: set[str] = set()
        beats: list[ReelBeat] = []
        for idx, raw_beat in enumerate((data.get("beats") or [])[:5]):
            title = str(raw_beat.get("on_screen_title", "")).strip()
            narration = str(raw_beat.get("narration", "")).strip()
            if not (title and narration):
                continue
            img_url = self._resolve_visual_url(
                raw_beat,
                details.images,
                used_urls,
                allow_steam=not is_valorant_story,
            )
            if img_url is None:
                img_url = _find_entity_image_from_text(narration, used_urls)
            if img_url is None:
                img_url = _find_entity_image_from_text(article.title, used_urls)
            if img_url is None and article.image_url and article.image_url not in used_urls:
                img_url = article.image_url
                used_urls.add(article.image_url)
            if img_url is None:
                img_url = beats[0].image_url if beats and beats[0].image_url else article.image_url
            beats.append(
                ReelBeat(
                    on_screen_title=title,
                    narration=narration,
                    highlight_tag=str(raw_beat.get("highlight_tag", "VALORANT")).upper()[:20],
                    image_url=img_url,
                )
            )

        pkg = PostPackage(
            article=article,
            post_format="reel",
            category_tag=str(data.get("category_tag", "VALORANT NEWS")).upper()[:22],
            headline=str(data.get("headline", article.title)).strip(),
            subheadline=str(data.get("subheadline", "")).strip(),
            reel_beats=beats,
            caption=str(data.get("caption", article.summary)).strip(),
            hashtags=[str(t).strip() for t in (data.get("hashtags") or [])],
            yt_title=str(data.get("yt_title", "")).strip()[:52],
            debate_question=str(data.get("debate_question", "")).strip(),
            series_format=series_format,
        )
        if enable_hook_scorer:
            pkg = self._review_and_sharpen_reel_package(pkg, context, min_hook_score=min_hook_score)
        return pkg

    def generate_comment_qa_package(
        self,
        comment_item: dict,
        top_performers: list | None = None,
    ) -> PostPackage:
        """Turn an interesting viewer comment into a 4-5 beat Comment Q&A Short/Reel."""
        from datetime import datetime, timezone

        author = str(comment_item.get("author") or "viewer").lstrip("@")
        comment_text = str(comment_item.get("text") or "").strip()
        post_title = str(comment_item.get("post_title") or "Valorant Update").strip()
        post_context = str(comment_item.get("post_context") or "").strip()
        winners_block = self._format_winners_section(top_performers)

        prompt = f"""You are a viral gaming Reels creator for {self.brand_config.name} ({self.brand_config.handle}).
A viewer (@{author}) left this comment on our post "{post_title}":
"{comment_text}"

Original Post Context:
{post_context[:1200]}
{winners_block}
Task: Create a 4-5 beat Comment Q&A Short (42-55 spoken words total) replying directly to this viewer's point with clear facts + our creator opinion.

Rules:
- Beat 0 (0-3s Hook): Call out the question/take immediately ("Someone asked in the comments...", "One of you guys asked why...").
- Beats 1-3: Give the real answer/breakdown + our honest creator take.
- Final beat: Ask viewers if they agree.
- "image_query": Exact Valorant agent, pro player, org, or weapon name discussed in each beat (never generic "Valorant").
- "yt_title": Under 52 characters, search-friendly phrase without #Shorts.

Return strict JSON:
{{
  "headline": "STRING",
  "yt_title": "STRING",
  "subheadline": "STRING",
  "debate_question": "STRING",
  "beats": [
    {{"highlight_tag": "STRING", "on_screen_title": "STRING", "narration": "STRING", "image_query": "STRING"}}
  ],
  "caption": "STRING",
  "hashtags": ["STRING"]
}}"""
        data = self._call_json(prompt)
        used_urls: set[str] = set()
        beats: list[ReelBeat] = []
        for raw_beat in (data.get("beats") or [])[:5]:
            title = str(raw_beat.get("on_screen_title") or "").strip()
            narration = str(raw_beat.get("narration") or "").strip()
            if not (title and narration):
                continue
            q = str(raw_beat.get("image_query") or "").strip()
            img_url = search_feature_image(q, exclude_urls=used_urls) if q else None
            if img_url:
                used_urls.add(img_url)
            else:
                img_url = _find_entity_image_from_text(f"{title} {narration} {post_title}", used_urls)
            beats.append(
                ReelBeat(
                    on_screen_title=title,
                    narration=narration,
                    highlight_tag=str(raw_beat.get("highlight_tag", "COMMENT Q&A")).upper()[:20],
                    image_url=img_url,
                )
            )

        pseudo_url = str(comment_item.get("permalink") or f"https://www.youtube.com/watch?v={comment_item.get('video_id', 'qa')}#comment-{comment_item.get('comment_id', '0')}")
        article = NewsArticle(
            title=f"Comment Q&A: {comment_text[:80]}",
            url=pseudo_url,
            source=f"Viewer Q&A (@{author})",
            published_at=datetime.now(timezone.utc),
            summary=comment_text,
            image_url=beats[0].image_url if beats else None,
        )
        return PostPackage(
            article=article,
            post_format="reel",
            category_tag="COMMENT Q&A",
            headline=str(data.get("headline", article.title)).strip(),
            subheadline=str(data.get("subheadline", f"Replying to @{author}")).strip(),
            reel_beats=beats,
            caption=str(data.get("caption", f"Replying to @{author}: {comment_text}")).strip(),
            hashtags=[str(t).strip() for t in (data.get("hashtags") or ["#Valorant", "#Shorts", "#ValorantUpdates"])],
            yt_title=str(data.get("yt_title", "")).strip()[:52],
            debate_question=str(data.get("debate_question", "")).strip(),
            series_format="comment_qa",
        )

    def generate_post_package(
        self,
        article: NewsArticle,
        forced_format: Literal["single", "carousel", "reel"] | None = None,
        series_format: str = "news_drama",
        top_performers: list | None = None,
        enable_hook_scorer: bool = True,
        min_hook_score: int = 8,
    ) -> PostPackage:
        """Create the visual headline, optional carousel slides or Reel beats, and caption."""
        preferred = forced_format or self.posting_config.preferred_format
        if preferred == "reel":
            return self.generate_reel_package(
                article,
                series_format=series_format,
                top_performers=top_performers,
                enable_hook_scorer=enable_hook_scorer,
                min_hook_score=min_hook_score,
            )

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
                        "post_context": str(c.get("post_context", ""))[:800],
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
- Match the vibe: banter back on memes/jokes (e.g. Clove/Chamber nerfs), discuss VCT roster takes (nAts, Team Liquid, Fnatic, minny/marteen), answer honest questions directly using post_context, appreciate hype/compliments.
- If a comment discusses real-world serious/sensitive topics (legal/safety threats like SicK/Kyedae), stay respectful, calm, and factual—never joke.
- Avoid generic bot replies ("Thanks for sharing!", "Interesting point!"), never claim we have a "full breakdown video", and never invent unmentioned patch notes.
- Double check spelling and grammar; if a viewer isn't speaking English, match their language naturally.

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
