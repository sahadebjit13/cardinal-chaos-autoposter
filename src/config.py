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
    max_posts_per_day: int = 4
    min_hours_between_posts: float = 2.0
    lookback_hours: int = 24
    preferred_format: str = "auto"  # "auto" | "single" | "carousel"
    dedup_similarity_threshold: float = 0.55
    history_retention_days: int = 30


@dataclass(frozen=True)
class AIConfig:
    model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.4
    max_candidates_to_evaluate: int = 15
    include_hashtags_count: int = 10
    tone: str = "sharp, hype, informative gaming journalism"


@dataclass(frozen=True)
class InstagramConfig:
    graph_api_version: str = "v21.0"
    container_poll_interval_sec: int = 4
    container_poll_timeout_sec: int = 120


@dataclass(frozen=True)
class FeedConfig:
    name: str
    url: str
    enabled: bool = True


@dataclass(frozen=True)
class Settings:
    brand: BrandConfig = field(default_factory=BrandConfig)
    posting: PostingConfig = field(default_factory=PostingConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    instagram: InstagramConfig = field(default_factory=InstagramConfig)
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
        ai=_build_section(AIConfig, raw.get("ai")),
        instagram=_build_section(InstagramConfig, raw.get("instagram")),
        feeds=feeds,
    )
