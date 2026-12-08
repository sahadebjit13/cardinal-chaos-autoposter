"""Gaming news RSS/Atom fetcher and article metadata extractor."""

from __future__ import annotations

from calendar import timegm
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import re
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
class ArticleImage:
    url: str
    caption: str = ""


@dataclass
class ArticleDetails:
    text: str
    images: list[ArticleImage]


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


_IGNORED_IMAGE_PATTERNS = (
    "logo", "avatar", "icon", "badge", "emoji", "sprite", "pixel", "1x1", "author", "profile",
)


def _is_usable_article_image(url: str, width_attr: str | None = None, height_attr: str | None = None) -> bool:
    lower = url.lower()
    if not lower.startswith(("http://", "https://")):
        return False
    if any(lower.split("?")[0].endswith(ext) for ext in (".svg", ".gif", ".ico")):
        return False
    if any(pat in lower for pat in _IGNORED_IMAGE_PATTERNS):
        return False
    for raw_dim in (width_attr, height_attr):
        if raw_dim and raw_dim.isdigit() and int(raw_dim) < 220:
            return False
    return True


def _pick_img_url(img_tag: Any, base_url: str) -> str | None:
    for attr in ("src", "data-src", "data-lazy-src", "data-original"):
        val = img_tag.get(attr)
        if val and not str(val).startswith("data:"):
            return urljoin(base_url, str(val).strip())
    srcset = img_tag.get("srcset") or img_tag.get("data-srcset")
    if srcset:
        candidates = [part.strip().split(" ")[0] for part in str(srcset).split(",") if part.strip()]
        if candidates:
            return urljoin(base_url, candidates[-1])
    return None


def fetch_article_details(
    article_url: str,
    hero_image_url: str | None = None,
    max_chars: int = 3000,
    max_images: int = 10,
    timeout: int = 12,
) -> ArticleDetails:
    """Fetch clean body paragraphs and inline feature images from an article page."""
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
        joined = "\n\n".join(meaningful)[:max_chars]

        images: list[ArticleImage] = []
        seen_urls: set[str] = set()
        if hero_image_url:
            seen_urls.add(hero_image_url.split("?")[0])

        for img in container.find_all("img"):
            raw_url = _pick_img_url(img, article_url)
            if not raw_url:
                continue
            if not _is_usable_article_image(raw_url, img.get("width"), img.get("height")):
                continue
            dedup_key = raw_url.split("?")[0]
            if dedup_key in seen_urls:
                continue
            seen_urls.add(dedup_key)

            caption_parts: list[str] = []
            alt = " ".join(str(img.get("alt") or "").split())
            if alt:
                caption_parts.append(alt)
            figure = img.find_parent("figure")
            if figure:
                figcap = figure.find("figcaption")
                if figcap:
                    cap_txt = " ".join(figcap.get_text(" ", strip=True).split())
                    if cap_txt and cap_txt not in caption_parts:
                        caption_parts.append(cap_txt)

            images.append(ArticleImage(url=raw_url, caption=" — ".join(caption_parts)[:220]))
            if len(images) >= max_images:
                break

        return ArticleDetails(text=joined, images=images)
    except Exception as exc:
        logger.debug("Could not fetch article details from %s: %s", article_url, exc)
        return ArticleDetails(text="", images=[])


def fetch_article_text(article_url: str, max_chars: int = 3000, timeout: int = 12) -> str:
    """Fetch clean body paragraphs from an article page for richer AI summarization."""
    return fetch_article_details(article_url, max_chars=max_chars, timeout=timeout).text


def _steam_title_matches(query: str, app_name: str) -> bool:
    """Reject wrong sequels/editions when Steam search falls back to an older title."""
    q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    a_tokens = set(re.findall(r"[a-z0-9]+", app_name.lower()))
    if not q_tokens or not a_tokens:
        return False
    q_nums = {t for t in q_tokens if t.isdigit()}
    if q_nums and not q_nums.issubset(a_tokens):
        return False
    overlap = len(q_tokens & a_tokens) / len(q_tokens)
    return overlap >= 0.6


def _search_steam_image(query: str, timeout: int = 10) -> str | None:
    try:
        resp = requests.get(
            "https://store.steampowered.com/api/storesearch/",
            params={"term": query, "l": "english", "cc": "US"},
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )
        resp.raise_for_status()
        items = resp.json().get("items") or []
        matching = [it for it in items if _steam_title_matches(query, str(it.get("name", "")))]
        if not matching:
            return None
        app_id = matching[0].get("id")
        if not app_id:
            return None
        details_resp = requests.get(
            "https://store.steampowered.com/api/appdetails",
            params={"appids": str(app_id)},
            headers=DEFAULT_HEADERS,
            timeout=timeout,
        )
        details_resp.raise_for_status()
        app_data = (details_resp.json().get(str(app_id)) or {}).get("data") or {}
        screenshots = app_data.get("screenshots") or []
        if screenshots and screenshots[0].get("path_full"):
            return str(screenshots[0]["path_full"])
        if app_data.get("header_image"):
            return str(app_data["header_image"])
    except Exception as exc:
        logger.debug("Steam image search failed for %r: %s", query, exc)
    return None


def _search_wikipedia_image(query: str, timeout: int = 10) -> str | None:
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": 3,
                "prop": "pageimages",
                "piprop": "thumbnail|original",
                "pithumbsize": 1200,
                "format": "json",
            },
            headers={"User-Agent": "CardinalChaosAutoposter/1.0 (https://github.com)"},
            timeout=timeout,
        )
        resp.raise_for_status()
        pages = (resp.json().get("query") or {}).get("pages") or {}
        ordered = sorted(pages.values(), key=lambda p: p.get("index", 99))
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        for page in ordered:
            page_title = str(page.get("title", "")).lower()
            title_tokens = set(re.findall(r"[a-z0-9]+", page_title))
            if q_tokens and len(q_tokens & title_tokens) / len(q_tokens) < 0.5:
                continue
            thumb = (page.get("thumbnail") or {}).get("source")
            orig = (page.get("original") or {}).get("source")
            candidate = thumb or orig
            if candidate and ".svg" not in str(candidate).lower():
                return str(candidate)
    except Exception as exc:
        logger.debug("Wikipedia image search failed for %r: %s", query, exc)
    return None


_VALORANT_CACHE: dict[str, list[dict[str, Any]]] = {}


def _get_valorant_endpoint(endpoint: str) -> list[dict[str, Any]]:
    if endpoint not in _VALORANT_CACHE:
        try:
            resp = requests.get(
                f"https://valorant-api.com/v1/{endpoint}",
                headers=DEFAULT_HEADERS,
                timeout=10,
            )
            resp.raise_for_status()
            _VALORANT_CACHE[endpoint] = resp.json().get("data") or []
        except Exception as exc:
            logger.debug("valorant-api.com/%s failed: %s", endpoint, exc)
            _VALORANT_CACHE[endpoint] = []
    return _VALORANT_CACHE[endpoint]


def _search_valorant_image(query: str, exclude_urls: set[str] | None = None) -> str | None:
    """Match Valorant agents, maps, or skin bundles from official valorant-api.com HD assets."""
    q_lower = query.lower()
    tokens = set(re.findall(r"[a-z0-9]+", q_lower))
    exclude = exclude_urls or set()

    for agent in _get_valorant_endpoint("agents?isPlayableCharacter=true"):
        name = str(agent.get("displayName", "")).lower()
        img = agent.get("fullPortrait") or agent.get("displayIcon")
        if name and img and img not in exclude and (name in q_lower or name in tokens):
            return str(img)

    for gmap in _get_valorant_endpoint("maps"):
        name = str(gmap.get("displayName", "")).lower()
        img = gmap.get("splash") or gmap.get("listViewIcon")
        if name and img and img not in exclude and (name in q_lower or name in tokens):
            return str(img)

    for bundle in _get_valorant_endpoint("bundles"):
        name = str(bundle.get("displayName", "")).lower()
        img = bundle.get("displayIcon") or bundle.get("displayIcon2")
        if name and len(name) > 3 and img and img not in exclude and name in q_lower:
            return str(img)

    if "valorant" in tokens or "vct" in tokens or "riot" in tokens:
        for gmap in _get_valorant_endpoint("maps"):
            img = gmap.get("splash")
            if img and img not in exclude:
                return str(img)
    return None


def search_feature_image(query: str, exclude_urls: set[str] | None = None) -> str | None:
    """Find a free, high-resolution context image via Valorant API, Steam Store, or Wikipedia."""
    cleaned = " ".join(query.strip().split())
    if not cleaned:
        return None
    return (
        _search_valorant_image(cleaned, exclude_urls=exclude_urls)
        or _search_steam_image(cleaned)
        or _search_wikipedia_image(cleaned)
    )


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
