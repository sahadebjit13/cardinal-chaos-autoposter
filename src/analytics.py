"""Sync YouTube & Instagram engagement metrics back into state.json for feedback optimization."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys

from dotenv import load_dotenv

from src.config import load_settings
from src.instagram import InstagramPublisher
from src.state_manager import StateManager
from src.youtube import YouTubePublisher

logger = logging.getLogger("analytics")


def sync_analytics(
    config_path: Path = Path("config/settings.yaml"),
    state_path: Path = Path("data/state.json"),
    retention_days: int | None = None,
) -> dict:
    """Pull latest views/likes/comments/shares/saves from YouTube & Instagram and save to state.json."""
    load_dotenv(".env")
    settings = load_settings(config_path)
    state = StateManager.load(state_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    yt_metrics: dict[str, dict[str, int]] = {}
    ig_metrics: dict[str, dict[str, int]] = {}

    try:
        yt_pub = YouTubePublisher(settings.youtube)
        if yt_pub.is_configured():
            yt_ids = [rec.youtube_video_id for rec in state.posted_articles if rec.youtube_video_id]
            if yt_ids:
                yt_metrics = yt_pub.fetch_video_metrics(yt_ids)
    except Exception as exc:
        logger.warning("YouTube analytics sync skipped: %s", exc)

    try:
        ig_pub = InstagramPublisher(settings.instagram)
        ig_metrics = ig_pub.fetch_media_metrics(limit=40)
    except Exception as exc:
        logger.warning("Instagram analytics sync skipped: %s", exc)

    updated = 0
    for rec in state.posted_articles:
        changed = False
        if rec.youtube_video_id and rec.youtube_video_id in yt_metrics:
            ym = yt_metrics[rec.youtube_video_id]
            rec.yt_views = ym["views"]
            rec.yt_likes = ym["likes"]
            rec.yt_comments = ym["comments"]
            changed = True
        if rec.instagram_media_id and rec.instagram_media_id in ig_metrics:
            im = ig_metrics[rec.instagram_media_id]
            rec.ig_views = im["views"]
            rec.ig_likes = im["likes"]
            rec.ig_comments = im["comments"]
            rec.ig_shares = im["shares"]
            rec.ig_saves = im["saves"]
            changed = True
        if changed:
            rec.metrics_updated_at = now_iso
            updated += 1

    if updated:
        state.save(retention_days=retention_days or settings.posting.history_retention_days)

    top = [
        {
            "title": rec.headline or rec.title,
            "series_format": rec.series_format,
            "yt_views": rec.yt_views,
            "ig_views": rec.ig_views,
            "engagement_score": rec.engagement_score,
        }
        for rec in state.top_performing_posts(limit=3)
    ]
    return {
        "updated_records": updated,
        "yt_synced": len(yt_metrics),
        "ig_synced": len(ig_metrics),
        "top_performers": top,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Sync YouTube & Instagram engagement analytics")
    parser.add_argument("--config", type=Path, default=Path("config/settings.yaml"))
    parser.add_argument("--state", type=Path, default=Path("data/state.json"))
    args = parser.parse_args()
    summary = sync_analytics(config_path=args.config, state_path=args.state)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
