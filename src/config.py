"""Configuration loader for the gaming news autoposter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class BrandConfig:
    name: str = "PIXEL PULSE"
    handle: str = "@pixelpulse.gg"
    accent_color: str = "#FF3B5C"
    secondary_color: str = "#7C3AED"
    background_color: str = "#0D0F17"
    text_color: str = "#F8FAFC"
    muted_color: str = "#94A3B8"
    cta_footer: str = "Follow @pixelpulse.gg for daily gaming news"


@dataclass(frozen=True)
class PostingConfig:
    max_posts_per_run: int = 1
    max_posts_per_day: int = 3
    min_hours_between_posts: float = 4.0
    lookback_hours: int = 48
    preferred_format: str = "reel"  # "reel" | "carousel" | "single" | "auto"
    dedup_similarity_threshold: float = 0.45
    history_retention_days: int = 30


@dataclass(frozen=True)
class ReelConfig:
    tts_provider: str = "gemini"  # "gemini" | "edge"
    gemini_voice: str = "voice_pziuxq6owj6c"
    gemini_tts_style: str = "casual, quick conversational pacing"
    audio_tempo: float = 1.06
    voice: str = "en-US-BrianMultilingualNeural"
    voice_rate: str = "+16%"
    fps: int = 30
    share_to_feed: bool = True
    trial_strategy: str = ""
    background_music_volume: float = 0.12
    layout_modes: list[str] = field(default_factory=lambda: ["split_screen", "gameplay_overlay"])


@dataclass(frozen=True)
class AIConfig:
    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.5
    max_candidates_to_evaluate: int = 25
    include_hashtags_count: int = 14
    niche_focus: str = (
        "Valorant controversies, Riot Games drama, VCT esports, agent nerfs/buffs, "
        "and viral competitive FPS / mega AAA news"
    )
    tone: str = "punchy, high-energy gaming commentary"


@dataclass(frozen=True)
class InstagramConfig:
    graph_api_version: str = "v21.0"
    container_poll_interval_sec: int = 5
    container_poll_timeout_sec: int = 300


@dataclass(frozen=True)
class YouTubeConfig:
    enabled: bool = True
    category_id: str = "20"  # 20 = Gaming
    privacy_status: str = "public"
    made_for_kids: bool = False
    default_language: str = "en"
    credentials_dir: str = "credentials"
    post_opening_comment: bool = True


@dataclass(frozen=True)
class GrowthConfig:
    enable_hook_scorer: bool = True
    min_hook_score: int = 8
    rotate_series_formats: bool = True
    auto_reply_comments: bool = True
    sync_analytics: bool = True
    weekly_recap_enabled: bool = True


@dataclass(frozen=True)
class FeedConfig:
    name: str
    url: str
    enabled: bool = True


@dataclass(frozen=True)
class Settings:
    brand: BrandConfig = field(default_factory=BrandConfig)
    posting: PostingConfig = field(default_factory=PostingConfig)
    reel: ReelConfig = field(default_factory=ReelConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    instagram: InstagramConfig = field(default_factory=InstagramConfig)
    youtube: YouTubeConfig = field(default_factory=YouTubeConfig)
    growth: GrowthConfig = field(default_factory=GrowthConfig)
    feeds: list[FeedConfig] = field(default_factory=list)


def _build_section(cls: type[Any], data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = {f for f in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_settings(config_path: Path) -> Settings:
    """Load YAML settings into a strongly-typed Settings object."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    feeds = [
        FeedConfig(
            name=item["name"],
            url=item["url"],
            enabled=item.get("enabled", True),
        )
        for item in raw.get("feeds", [])
        if item.get("enabled", True)
    ]
    return Settings(
        brand=_build_section(BrandConfig, raw.get("brand")),
        posting=_build_section(PostingConfig, raw.get("posting")),
        reel=_build_section(ReelConfig, raw.get("reel")),
        ai=_build_section(AIConfig, raw.get("ai")),
        instagram=_build_section(InstagramConfig, raw.get("instagram")),
        youtube=_build_section(YouTubeConfig, raw.get("youtube")),
        growth=_build_section(GrowthConfig, raw.get("growth")),
        feeds=feeds,
    )
