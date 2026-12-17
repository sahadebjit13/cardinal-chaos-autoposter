"""Main entry point for the automated Gaming News -> Instagram pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys

from dotenv import load_dotenv

from src.agent import GamingNewsAgent, PostPackage, build_mock_package, choose_next_series_format
from src.analytics import sync_analytics
from src.comment_replier import reply_to_all_comments
from src.config import load_settings
from src.instagram import InstagramPublisher
from src.news_fetcher import fetch_og_image, fetch_recent_news
from src.reel_maker import ReelMaker, choose_next_layout_mode
from src.renderer import PostRenderer
from src.state_manager import StateManager
from src.uploader import upload_slides, upload_video
from src.youtube import YouTubePublisher

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("autoposter")


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:48] or "gaming-news"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch latest gaming news, generate AI Instagram post, and publish automatically."
    )
    parser.add_argument("--config", type=Path, default=Path("config/settings.yaml"))
    parser.add_argument("--state", type=Path, default=Path("data/state.json"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render slides and caption locally without uploading or posting to Instagram.",
    )
    parser.add_argument(
        "--mock-ai",
        action="store_true",
        help="Use deterministic mock copy instead of calling Gemini API (for offline tests).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cooldown and daily post limits.",
    )
    parser.add_argument(
        "--format",
        choices=["auto", "reel", "single", "carousel", "weekly_recap"],
        default=None,
        help="Override post format from settings.yaml.",
    )
    return parser.parse_args(argv)


def _pick_qa_comment(settings, state: StateManager) -> dict | None:
    """Find an unseen question-style viewer comment from Instagram or YouTube for a Q&A Short."""
    candidates: list[dict] = []
    try:
        ig = InstagramPublisher(settings.instagram)
        candidates.extend(ig.list_unanswered_comments(max_media=10))
    except Exception:
        pass
    try:
        yt = YouTubePublisher(settings.youtube)
        if yt.is_configured():
            candidates.extend(yt.list_unanswered_comments(max_videos=10))
    except Exception:
        pass
    for c in candidates:
        txt = str(c.get("text") or "").strip()
        cid = str(c.get("comment_id") or "")
        if len(txt) < 12 or ("?" not in txt and len(txt.split()) < 6):
            continue
        pseudo_url = str(c.get("permalink") or f"https://www.youtube.com/watch?v={c.get('video_id', 'qa')}#comment-{cid}")
        if not state.is_duplicate(pseudo_url, f"Comment Q&A: {txt[:80]}"):
            return c
    return None


def run_pipeline(args: argparse.Namespace) -> int:
    load_dotenv()
    settings = load_settings(args.config)
    state = StateManager.load(args.state)

    if args.format == "weekly_recap":
        if not settings.growth.weekly_recap_enabled and not args.force:
            logger.info("Weekly recap is disabled in config/settings.yaml; skipping.")
            return 0
        from src.longform_recap import build_weekly_recap

        res = build_weekly_recap(
            config_path=args.config,
            state_path=args.state,
            output_root=args.output,
            upload=not args.dry_run,
        )
        logger.info("Weekly recap result: %s", res)
        return 0

    if not args.dry_run and not args.mock_ai:
        if settings.growth.sync_analytics:
            try:
                sync_summary = sync_analytics(config_path=args.config, state_path=args.state)
                logger.info("Analytics sync: %s", sync_summary)
                state = StateManager.load(args.state)
            except Exception as exc:
                logger.warning("Analytics sync warning: %s", exc)
        if settings.growth.auto_reply_comments:
            try:
                rep_summary = reply_to_all_comments(config_path=args.config, platform="all", max_items=12)
                logger.info(
                    "Comment replies -> YT:%d IG:%d",
                    len(rep_summary["youtube"]["replied"]),
                    len(rep_summary["instagram"]["replied"]),
                )
            except Exception as exc:
                logger.warning("Auto-reply warning: %s", exc)

    if not args.force:
        allowed, reason = state.can_post_now(
            max_posts_per_day=settings.posting.max_posts_per_day,
            min_hours_between_posts=settings.posting.min_hours_between_posts,
        )
        if not allowed:
            logger.info("Skipping run: %s", reason)
            return 0

    forced_fmt = None if args.format in (None, "auto") else args.format
    selected = None
    package: PostPackage | None = None
    top_winners = state.top_performing_posts(limit=3)

    if not args.mock_ai and settings.growth.rotate_series_formats and (forced_fmt in (None, "reel")):
        qa_comment = _pick_qa_comment(settings, state) if not args.dry_run else None
        next_series = choose_next_series_format(state.recent_series_formats(), has_qa_question=qa_comment is not None)
        if next_series == "comment_qa" and qa_comment is not None:
            agent = GamingNewsAgent(settings.ai, settings.brand, settings.posting)
            package = agent.generate_comment_qa_package(qa_comment, top_performers=top_winners)
            selected = package.article

    if package is None:
        logger.info("Fetching recent gaming news from %d feeds...", len(settings.feeds))
        all_articles = fetch_recent_news(
            settings.feeds,
            lookback_hours=settings.posting.lookback_hours,
        )
        logger.info("Fetched %d recent articles.", len(all_articles))

        unseen = [
            art
            for art in all_articles
            if not state.is_duplicate(
                art.url,
                art.title,
                similarity_threshold=settings.posting.dedup_similarity_threshold,
            )
        ]
        logger.info("%d unseen articles after deduplication.", len(unseen))
        if not unseen:
            logger.info("No new stories to post right now.")
            return 0

        if args.mock_ai:
            selected = unseen[0]
            if not selected.image_url:
                selected.image_url = fetch_og_image(selected.url)
            effective_fmt = forced_fmt or (
                settings.posting.preferred_format
                if settings.posting.preferred_format in ("single", "carousel", "reel")
                else "reel"
            )
            package = build_mock_package(selected, forced_format=effective_fmt)  # type: ignore[arg-type]
        else:
            agent = GamingNewsAgent(settings.ai, settings.brand, settings.posting)
            recent_titles = [rec.title for rec in state.posted_articles[-15:]]
            selected = agent.select_best_story(unseen, recent_titles=recent_titles)
            if selected is None:
                logger.info("Editor agent found no niche-worthy story in this batch.")
                return 0
            if not selected.image_url:
                selected.image_url = fetch_og_image(selected.url)
            next_series = (
                choose_next_series_format(state.recent_series_formats(), has_qa_question=False)
                if settings.growth.rotate_series_formats
                else "news_drama"
            )
            package = agent.generate_post_package(
                selected,
                forced_format=forced_fmt,  # type: ignore[arg-type]
                series_format=next_series,
                top_performers=top_winners,
                enable_hook_scorer=settings.growth.enable_hook_scorer,
                min_hook_score=settings.growth.min_hook_score,
            )

    assert selected is not None and package is not None
    logger.info(
        "Selected '%s' (%s) -> format=%s series=%s hook_score=%s",
        selected.title,
        selected.source,
        package.post_format,
        package.series_format,
        package.hook_score,
    )

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.output / f"{run_stamp}_{_slugify(package.headline)}"

    reel_maker: ReelMaker | None = None
    layout_mode = "split_screen"
    if package.post_format == "reel":
        layout_mode = choose_next_layout_mode(state.recent_layout_modes(), settings.reel.layout_modes)
        reel_maker = ReelMaker(settings.brand, settings.reel)
        reel_path = reel_maker.render_reel(
            package,
            run_dir,
            recent_broll=state.recent_broll_clips,
            layout_mode=layout_mode,
        )
        rendered_files = [str(reel_path)]
    else:
        renderer = PostRenderer(settings.brand)
        slide_paths = renderer.render_post(package, run_dir)
        rendered_files = [str(p) for p in slide_paths]

    (run_dir / "caption.txt").write_text(package.full_caption, encoding="utf-8")
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "source": selected.source,
                "url": selected.url,
                "original_title": selected.title,
                "post_format": package.post_format,
                "series_format": package.series_format,
                "layout_mode": layout_mode,
                "hook_score": package.hook_score,
                "category_tag": package.category_tag,
                "headline": package.headline,
                "yt_title": package.yt_title,
                "debate_question": package.debate_question,
                "subheadline": package.subheadline,
                "slides": [s.__dict__ for s in package.slides],
                "reel_beats": [b.__dict__ for b in package.reel_beats],
                "rendered_files": rendered_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Rendered %s (%s) output to %s", package.post_format, layout_mode, run_dir)

    if args.dry_run:
        logger.info("Dry-run enabled; skipping upload and Instagram publish.")
        return 0

    publisher = InstagramPublisher(settings.instagram)
    yt_video_id: str | None = None
    if package.post_format == "reel":
        video_path = Path(rendered_files[0])
        video_url = upload_video(video_path)
        logger.info("Uploaded Reel MP4 to Cloudinary: %s", video_url)
        trial = settings.reel.trial_strategy.strip() or None
        media_id = publisher.publish_reel(
            video_url,
            package.full_caption,
            trial_strategy=trial,  # type: ignore[arg-type]
            share_to_feed=settings.reel.share_to_feed,
        )
        logger.info("Successfully published to Instagram! Media ID: %s", media_id)

        yt_publisher = YouTubePublisher(settings.youtube)
        if yt_publisher.is_configured():
            try:
                yt_result = yt_publisher.publish(
                    video_path,
                    package,
                    related_longform_url=state.latest_weekly_recap_url,
                )
                yt_video_id = yt_result.video_id
                logger.info(
                    "Successfully published Short to YouTube (%s): %s | Studio: %s",
                    yt_result.privacy_status,
                    yt_result.url,
                    yt_result.studio_url,
                )
            except Exception as exc:
                logger.error("YouTube Shorts upload failed (Instagram succeeded): %s", exc)
    else:
        public_urls = upload_slides([Path(p) for p in rendered_files])
        logger.info("Uploaded %d slide(s) to public HTTPS host.", len(public_urls))
        media_id = publisher.publish(public_urls, package.full_caption)
        logger.info("Successfully published to Instagram! Media ID: %s", media_id)

    state.record_post(
        url=selected.url,
        title=selected.title,
        source=selected.source,
        post_format=package.post_format,
        instagram_media_id=media_id,
        youtube_video_id=yt_video_id,
        headline=package.headline,
        series_format=package.series_format,
        layout_mode=layout_mode,
        hook_score=package.hook_score,
    )
    if reel_maker is not None and reel_maker.last_used_broll:
        state.record_broll_usage(reel_maker.last_used_broll)
    state.save(retention_days=settings.posting.history_retention_days)
    logger.info("State updated and saved to %s", args.state)
    return 0


def main() -> None:
    args = parse_args()
    sys.exit(run_pipeline(args))


if __name__ == "__main__":
    main()
