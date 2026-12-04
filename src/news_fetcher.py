"""Gaming news RSS/Atom fetcher and article metadata extractor."""

from __future__ import annotations

from calendar import timegm
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import feedparser
import requests

from src.config import FeedConfig

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


@dataclass
class NewsArticle:
    title: str
    url: str
    source: str
    published_at: datetime
    summary: str
    image_url: str | None = None


def _clean_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(" ", strip=True)
    return " ".join(text.split())


def _parse_entry_datetime(entry: Any) -> datetime:
    parsed_struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed_struct:
        return datetime.fromtimestamp(timegm(parsed_struct), tz=timezone.utc)
    return datetime.now(timezone.utc)


def _extract_rss_image(entry: Any, base_url: str) -> str | None:
    for media in entry.get("media_content", []) or []:
        url = media.get("url")
        if url and not str(url).endswith(".svg"):
            return urljoin(base_url, str(url))

    for thumb in entry.get("media_thumbnail", []) or []:
        url = thumb.get("url")
        if url:
            return urljoin(base_url, str(url))

    for enc in entry.get("enclosures", []) or []:
        if str(enc.get("type", "")).startswith("image/") and enc.get("href"):
            return urljoin(base_url, str(enc["href"]))

    for block in [entry.get("summary", ""), *(c.get("value", "") for c in entry.get("content", []) or [])]:
        if "<img" in block:
            soup = BeautifulSoup(block, "html.parser")
            img = soup.find("img")
            if img and img.get("src"):
                return urljoin(base_url, str(img["src"]))
    return None


def fetch_og_image(article_url: str, timeout: int = 12) -> str | None:
    """Fallback to scraping og:image or twitter:image from the article page."""
    try:
        resp = requests.get(article_url, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for attr_key, attr_val in [
            ("property", "og:image"),
            ("name", "twitter:image"),
            ("property", "twitter:image"),
        ]:
            tag = soup.find("meta", attrs={attr_key: attr_val})
            if tag and tag.get("content"):
                return urljoin(article_url, str(tag["content"]).strip())
    except Exception as exc:
        logger.debug("Could not fetch og:image from %s: %s", article_url, exc)
    return None


def fetch_article_text(article_url: str, max_chars: int = 3000, timeout: int = 12) -> str:
    """Fetch clean body paragraphs from an article page for richer AI summarization."""
    try:
        resp = requests.get(article_url, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "aside", "header"]):
            tag.decompose()
        container = soup.find("article") or soup.body or soup
        paragraphs = [
            " ".join(p.get_text(" ", strip=True).split())
            for p in container.find_all("p")
        ]
        meaningful = [p for p in paragraphs if len(p) > 40]
        joined = "\n\n".join(meaningful)
        return joined[:max_chars]
    except Exception as exc:
        logger.debug("Could not fetch article body from %s: %s", article_url, exc)
        return ""


def fetch_recent_news(
    feeds: list[FeedConfig],
    lookback_hours: int = 24,
    timeout: int = 15,
) -> list[NewsArticle]:
    """Fetch and merge recent gaming news articles across all enabled RSS/Atom feeds."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    articles: list[NewsArticle] = []

    for feed in feeds:
        if not feed.enabled:
            continue
        try:
            resp = requests.get(feed.url, headers=DEFAULT_HEADERS, timeout=timeout)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as exc:
            logger.warning("Failed to fetch feed %s (%s): %s", feed.name, feed.url, exc)
            continue

        for entry in parsed.entries:
            title = _clean_html(entry.get("title", ""))
            link = str(entry.get("link", "")).strip()
            if not title or not link:
                continue

            published_at = _parse_entry_datetime(entry)
            if published_at < cutoff:
                continue

            raw_summary = entry.get("summary") or entry.get("description") or ""
            summary = _clean_html(raw_summary)[:600]
            image_url = _extract_rss_image(entry, link)

            articles.append(
                NewsArticle(
                    title=title,
                    url=link,
                    source=feed.name,
                    published_at=published_at,
                    summary=summary,
                    image_url=image_url,
                )
            )

    articles.sort(key=lambda a: a.published_at, reverse=True)
    return articles
