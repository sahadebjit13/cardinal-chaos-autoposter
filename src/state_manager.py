"""State management for deduplication and posting rate limits."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from urllib.parse import urlparse, urlunparse


_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with", "new", "game", "games",
})


def normalize_url(url: str) -> str:
    """Strip tracking query parameters and trailing slashes for reliable matching."""
    parsed = urlparse(url.strip())
    clean_path = parsed.path.rstrip("/")
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), clean_path, "", "", ""))


def tokenize_title(title: str) -> set[str]:
    """Return meaningful lowercase tokens from a headline for similarity checks."""
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {w for w in words if len(w) > 1 and w not in _STOP_WORDS}


def title_similarity(title_a: str, title_b: str) -> float:
    """Compute Jaccard similarity between two headlines."""
    tokens_a = tokenize_title(title_a)
    tokens_b = tokenize_title(title_b)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union)


@dataclass
class PostedRecord:
    url: str
    normalized_url: str
    title: str
    source: str
    posted_at: str
    post_format: str = "single"
    instagram_media_id: str | None = None
    youtube_video_id: str | None = None
    headline: str = ""
    series_format: str = "news_drama"
    layout_mode: str = "split_screen"
    hook_score: int | None = None
    ig_views: int = 0
    ig_likes: int = 0
    ig_comments: int = 0
    ig_shares: int = 0
    ig_saves: int = 0
    yt_views: int = 0
    yt_likes: int = 0
    yt_comments: int = 0
    metrics_updated_at: str | None = None

    @property
    def engagement_score(self) -> float:
        return float(
            self.yt_views
            + self.ig_views
            + 20 * (self.yt_likes + self.ig_likes)
            + 50 * (self.yt_comments + self.ig_comments + self.ig_shares + self.ig_saves)
        )


@dataclass
class StateManager:
    state_path: Path
    posted_articles: list[PostedRecord] = field(default_factory=list)
    last_post_at: str | None = None
    recent_broll_clips: list[str] = field(default_factory=list)
    last_weekly_recap_at: str | None = None
    latest_weekly_recap_url: str | None = None

    @classmethod
    def load(cls, state_path: Path) -> StateManager:
        if not state_path.exists():
            return cls(state_path=state_path)
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        valid = set(PostedRecord.__dataclass_fields__)
        records = [PostedRecord(**{k: v for k, v in item.items() if k in valid}) for item in raw.get("posted_articles", [])]
        return cls(
            state_path=state_path,
            posted_articles=records,
            last_post_at=raw.get("last_post_at"),
            recent_broll_clips=list(raw.get("recent_broll_clips", [])),
            last_weekly_recap_at=raw.get("last_weekly_recap_at"),
            latest_weekly_recap_url=raw.get("latest_weekly_recap_url"),
        )

    def save(self, retention_days: int = 30) -> None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        kept: list[PostedRecord] = []
        for rec in self.posted_articles:
            try:
                dt = datetime.fromisoformat(rec.posted_at)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt >= cutoff:
                    kept.append(rec)
            except ValueError:
                kept.append(rec)
        self.posted_articles = kept
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "posted_articles": [rec.__dict__ for rec in self.posted_articles],
            "last_post_at": self.last_post_at,
            "recent_broll_clips": self.recent_broll_clips[-100:],
            "last_weekly_recap_at": self.last_weekly_recap_at,
            "latest_weekly_recap_url": self.latest_weekly_recap_url,
        }
        self.state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def top_performing_posts(self, limit: int = 3) -> list[PostedRecord]:
        scored = [rec for rec in self.posted_articles if rec.engagement_score > 0]
        scored.sort(key=lambda r: r.engagement_score, reverse=True)
        return scored[:limit]

    def recent_series_formats(self, limit: int = 6) -> list[str]:
        return [rec.series_format for rec in self.posted_articles[-limit:]]

    def recent_layout_modes(self, limit: int = 4) -> list[str]:
        return [rec.layout_mode for rec in self.posted_articles[-limit:] if rec.post_format == "reel"]

    def record_broll_usage(self, clip_names: list[str], max_history: int = 100) -> None:
        for name in clip_names:
            if name in self.recent_broll_clips:
                self.recent_broll_clips.remove(name)
            self.recent_broll_clips.append(name)
        self.recent_broll_clips = self.recent_broll_clips[-max_history:]

    def is_duplicate(self, url: str, title: str, similarity_threshold: float = 0.55) -> bool:
        norm = normalize_url(url)
        for rec in self.posted_articles:
            if rec.normalized_url == norm:
                return True
            if title_similarity(rec.title, title) >= similarity_threshold:
                return True
        return False

    def can_post_now(
        self,
        max_posts_per_day: int,
        min_hours_between_posts: float,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        now = now or datetime.now(timezone.utc)
        if self.last_post_at:
            last_dt = datetime.fromisoformat(self.last_post_at)
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=timezone.utc)
            elapsed_hours = (now - last_dt).total_seconds() / 3600.0
            if elapsed_hours < min_hours_between_posts:
                return (
                    False,
                    f"Cooldown active: {elapsed_hours:.2f}h elapsed < {min_hours_between_posts}h minimum.",
                )

        day_ago = now - timedelta(hours=24)
        posts_last_24h = 0
        for rec in self.posted_articles:
            try:
                dt = datetime.fromisoformat(rec.posted_at)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt >= day_ago:
                    posts_last_24h += 1
            except ValueError:
                continue

        if posts_last_24h >= max_posts_per_day:
            return (
                False,
                f"Daily cap reached: {posts_last_24h}/{max_posts_per_day} posts in last 24h.",
            )
        return True, "OK"

    def record_post(
        self,
        url: str,
        title: str,
        source: str,
        post_format: str,
        instagram_media_id: str | None = None,
        youtube_video_id: str | None = None,
        headline: str = "",
        series_format: str = "news_drama",
        layout_mode: str = "split_screen",
        hook_score: int | None = None,
        now: datetime | None = None,
    ) -> None:
        now = now or datetime.now(timezone.utc)
        iso = now.isoformat()
        self.posted_articles.append(
            PostedRecord(
                url=url,
                normalized_url=normalize_url(url),
                title=title,
                source=source,
                posted_at=iso,
                post_format=post_format,
                instagram_media_id=instagram_media_id,
                youtube_video_id=youtube_video_id,
                headline=headline,
                series_format=series_format,
                layout_mode=layout_mode,
                hook_score=hook_score,
            )
        )
        self.last_post_at = iso
