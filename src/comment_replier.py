"""Reply to unanswered viewer comments on YouTube Shorts and Instagram Reels."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

from dotenv import load_dotenv

from src.agent import GamingNewsAgent
from src.config import load_settings
from src.instagram import InstagramPublisher
from src.youtube import YouTubePublisher

logger = logging.getLogger("comment_replier")


def reply_to_all_comments(
    config_path: Path = Path("config/settings.yaml"),
    platform: str = "all",
    dry_run: bool = False,
    max_items: int = 25,
) -> dict:
    """Fetch unanswered comments on YouTube and/or Instagram, draft Gemini replies, and post them."""
    load_dotenv(".env")
    settings = load_settings(config_path)

    results: dict = {
        "youtube": {"pending": 0, "replied": [], "error": None},
        "instagram": {"pending": 0, "replied": [], "error": None},
    }

    pending: list[dict] = []
    yt_pub: YouTubePublisher | None = None
    ig_pub: InstagramPublisher | None = None

    if platform in ("all", "yt", "youtube"):
        try:
            yt_pub = YouTubePublisher(settings.youtube)
            if yt_pub.is_configured():
                yt_comments = yt_pub.list_unanswered_comments(max_videos=max_items)
                results["youtube"]["pending"] = len(yt_comments)
                pending.extend(yt_comments)
        except Exception as exc:
            results["youtube"]["error"] = str(exc)
            logger.error("Failed to fetch YouTube comments: %s", exc)

    if platform in ("all", "ig", "instagram"):
        try:
            ig_pub = InstagramPublisher(settings.instagram)
            ig_comments = ig_pub.list_unanswered_comments(max_media=max_items)
            results["instagram"]["pending"] = len(ig_comments)
            pending.extend(ig_comments)
        except Exception as exc:
            results["instagram"]["error"] = str(exc)
            logger.error("Failed to fetch Instagram comments: %s", exc)

    if not pending:
        return results

    agent = GamingNewsAgent(settings.ai, settings.brand, settings.posting)
    drafted = agent.draft_comment_replies(pending)

    for item in pending:
        cid = str(item["comment_id"])
        plat = str(item["platform"])
        reply_text = drafted.get(cid, "").strip()
        if not reply_text:
            continue

        entry = {
            "comment_id": cid,
            "author": item.get("author"),
            "comment": item.get("text"),
            "reply": reply_text,
            "reply_id": None,
        }
        if dry_run:
            results[plat]["replied"].append(entry)
            continue

        try:
            if plat == "youtube" and yt_pub is not None:
                entry["reply_id"] = yt_pub.reply_to_comment(cid, reply_text)
            elif plat == "instagram" and ig_pub is not None:
                entry["reply_id"] = ig_pub.reply_to_comment(cid, reply_text)
            results[plat]["replied"].append(entry)
        except Exception as exc:
            logger.error("Failed replying to %s comment %s: %s", plat, cid, exc)
            if not results[plat]["error"]:
                results[plat]["error"] = str(exc)

    return results


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Reply to unanswered YouTube & Instagram comments")
    parser.add_argument("--config", type=Path, default=Path("config/settings.yaml"))
    parser.add_argument("--platform", choices=["all", "yt", "ig"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-items", type=int, default=25)
    args = parser.parse_args()

    summary = reply_to_all_comments(
        config_path=args.config,
        platform=args.platform,
        dry_run=args.dry_run,
        max_items=args.max_items,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
