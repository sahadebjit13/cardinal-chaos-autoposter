"""Gaming news RSS/Atom fetcher and article metadata extractor."""

from __future__ import annotations

from calendar import timegm
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Any
import unicodedata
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


_RESOLVED_GNEWS_CACHE: dict[str, str] = {}
_LIQUIPEDIA_CACHE: dict[str, str | None] = {}

_GENERIC_QUERY_NOISE = {
    "valorant", "vct", "riot", "games", "game", "esports", "pro", "player",
    "players", "streamer", "creator", "coach", "drama", "news", "update",
    "updates", "patch", "nerf", "buff", "photo", "image", "face", "roster",
    "controversy", "backlash", "cs2", "counter", "strike",
}


def resolve_article_url(article_url: str, timeout: int = 12) -> str:
    """Resolve Google News RSS wrapper links to the underlying publisher URL."""
    if not article_url or "news.google.com/rss/articles/" not in article_url:
        return article_url
    if article_url in _RESOLVED_GNEWS_CACHE:
        return _RESOLVED_GNEWS_CACHE[article_url]
    resolved = article_url
    try:
        resp = requests.get(article_url, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        cwiz = soup.select_one("c-wiz[data-p]")
        data_p = cwiz.get("data-p") if cwiz else ""
        if data_p:
            obj = json.loads(str(data_p).replace("%.@.", '["garturlreq",'))
            payload = {
                "f.req": json.dumps([[["Fbv4je", json.dumps(obj[:-6] + obj[-2:]), "null", "generic"]]])
            }
            batch = requests.post(
                "https://news.google.com/_/DotsSplashUi/data/batchexecute",
                headers={
                    "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                    "User-Agent": DEFAULT_HEADERS["User-Agent"],
                },
                data=payload,
                timeout=timeout,
            )
            batch.raise_for_status()
            for line in batch.text.splitlines():
                line = line.strip()
                if not line.startswith("["):
                    continue
                try:
                    outer = json.loads(line)
                except ValueError:
                    continue
                for entry in outer:
                    if isinstance(entry, list) and len(entry) >= 3 and entry[0] == "wrb.fr":
                        candidate = json.loads(entry[2])[1]
                        if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                            resolved = candidate
                            break
                if resolved != article_url:
                    break
    except Exception as exc:
        logger.debug("Could not decode Google News URL %s: %s", article_url, exc)
    _RESOLVED_GNEWS_CACHE[article_url] = resolved
    return resolved


def fetch_og_image(article_url: str, timeout: int = 12) -> str | None:
    """Fallback to scraping og:image or twitter:image from the resolved article page."""
    target_url = resolve_article_url(article_url, timeout=timeout)
    try:
        resp = requests.get(target_url, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        base_url = resp.url if isinstance(getattr(resp, "url", None), str) else target_url
        soup = BeautifulSoup(resp.text, "html.parser")
        for attr_key, attr_val in [
            ("property", "og:image"),
            ("name", "twitter:image"),
            ("property", "twitter:image"),
        ]:
            tag = soup.find("meta", attrs={attr_key: attr_val})
            if tag and tag.get("content"):
                candidate = urljoin(base_url, str(tag["content"]).strip())
                if "googleusercontent.com" in candidate.lower() and "=s0-w" in candidate.lower():
                    continue
                return candidate
    except Exception as exc:
        logger.debug("Could not fetch og:image from %s: %s", target_url, exc)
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
    if "googleusercontent.com" in lower and "=s0-w" in lower:
        return False
    size_match = re.search(r"-(\d{2,4})x(\d{2,4})\.(?:jpg|jpeg|png|webp)(?:\?|$)", lower)
    if size_match:
        w, h = int(size_match.group(1)), int(size_match.group(2))
        if w < 320 or h < 180:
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
    target_url = resolve_article_url(article_url, timeout=timeout)
    try:
        resp = requests.get(target_url, headers=DEFAULT_HEADERS, timeout=timeout)
        resp.raise_for_status()
        base_url = resp.url if isinstance(getattr(resp, "url", None), str) else target_url
        soup = BeautifulSoup(resp.text, "html.parser")
        og_tag = soup.find("meta", attrs={"property": "og:image"}) or soup.find("meta", attrs={"name": "twitter:image"})
        page_og = urljoin(base_url, str(og_tag["content"]).strip()) if og_tag and og_tag.get("content") else None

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
        elif page_og and _is_usable_article_image(page_og):
            seen_urls.add(page_og.split("?")[0])
            images.append(ArticleImage(url=page_og, caption="Article hero photo"))

        for img in container.find_all("img"):
            raw_url = _pick_img_url(img, base_url)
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


def _strip_gaming_filler(query: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z0-9'._-]+", query) if w.lower() not in _GENERIC_QUERY_NOISE]
    return " ".join(words).strip()


def _matches_phrase(phrase: str, text_lower: str) -> bool:
    if not phrase:
        return False
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text_lower))


def _ascii_fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


_WIKIPEDIA_GAMING_KEYWORDS = (
    "valorant", "riot games", "esports", "esport", "video game", "first-person shooter",
    "tactical shooter", "streamer", "twitch", "youtube", "youtuber", "gamer", "player",
    "team", "league of legends", "counter-strike", "fps", "overwatch", "fortnite",
    "apex legends", "gaming", "tournament",
)


def _search_wikipedia_image(
    query: str,
    exclude_urls: set[str] | None = None,
    require_gaming: bool = False,
    timeout: int = 10,
) -> str | None:
    exclude = exclude_urls or set()
    # Search exact query first so game/esports context ("Valorant", "VCT") is preserved on Wikipedia
    candidates = [query]
    cleaned_entity = _strip_gaming_filler(query)
    if cleaned_entity and len(cleaned_entity.split()) >= 1 and cleaned_entity.lower() != query.lower() and not any(
        w in query.lower() for w in ("vct", "americas", "pacific", "emea", "china")
    ):
        candidates.append(cleaned_entity)

    for search_q in candidates:
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": search_q,
                    "gsrlimit": 3,
                    "prop": "pageimages|extracts",
                    "piprop": "thumbnail|original",
                    "pithumbsize": 1200,
                    "exintro": 1,
                    "exsentences": 3,
                    "explaintext": 1,
                    "format": "json",
                },
                headers={"User-Agent": "CardinalChaosAutoposter/1.0 (https://github.com)"},
                timeout=timeout,
            )
            resp.raise_for_status()
            pages = (resp.json().get("query") or {}).get("pages") or {}
            ordered = sorted(pages.values(), key=lambda p: p.get("index", 99))
            q_tokens = set(re.findall(r"[a-z0-9]+", _ascii_fold(search_q).lower()))
            for page in ordered:
                page_title = _ascii_fold(str(page.get("title", ""))).lower()
                title_tokens = set(re.findall(r"[a-z0-9]+", page_title))
                if q_tokens and not q_tokens.issubset(title_tokens):
                    continue
                if require_gaming:
                    extract = str(page.get("extract") or "").lower()
                    haystack = f"{page_title} {extract}"
                    if not any(kw in haystack for kw in _WIKIPEDIA_GAMING_KEYWORDS):
                        continue
                thumb = (page.get("thumbnail") or {}).get("source")
                orig = (page.get("original") or {}).get("source")
                candidate = thumb or orig
                if candidate and str(candidate) not in exclude and ".svg" not in str(candidate).lower():
                    return str(candidate)
        except Exception as exc:
            logger.debug("Wikipedia image search failed for %r: %s", search_q, exc)
    return None


def _search_wikimedia_commons_image(
    query: str,
    exclude_urls: set[str] | None = None,
    timeout: int = 10,
) -> str | None:
    exclude = exclude_urls or set()
    search_q = query.strip()
    q_tokens = set(re.findall(r"[a-z0-9]+", _ascii_fold(search_q).lower()))
    if len(search_q) < 4 or not q_tokens:
        return None
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": "6",
                "gsrsearch": search_q,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|mime|dimensions",
                "iiurlwidth": 1200,
                "format": "json",
            },
            headers={"User-Agent": "CardinalChaosAutoposter/1.0 (https://github.com)"},
            timeout=timeout,
        )
        resp.raise_for_status()
        pages = sorted(
            ((resp.json().get("query") or {}).get("pages") or {}).values(),
            key=lambda p: p.get("index", 99),
        )
        for page in pages:
            file_title = _ascii_fold(str(page.get("title", ""))).lower()
            title_tokens = set(re.findall(r"[a-z0-9]+", file_title))
            if not q_tokens.issubset(title_tokens):
                continue
            info = (page.get("imageinfo") or [{}])[0]
            mime = str(info.get("mime", "")).lower()
            if mime not in ("image/jpeg", "image/png", "image/webp"):
                continue
            width = int(info.get("thumbwidth") or info.get("width") or 0)
            height = int(info.get("thumbheight") or info.get("height") or 0)
            if width < 400 or height < 300:
                continue
            url = info.get("thumburl") or info.get("url")
            if url and str(url) not in exclude:
                return str(url)
    except Exception as exc:
        logger.debug("Wikimedia Commons search failed for %r: %s", search_q, exc)
    return None


_LIQUIPEDIA_PLACEHOLDER_PATTERNS = ("noimage", "placeholder", "silhouette", "mystery", "unknown_player")


def _search_liquipedia_image(
    query: str,
    exclude_urls: set[str] | None = None,
    timeout: int = 10,
) -> str | None:
    """Look up real player, streamer, caster, or esports org photos via Liquipedia MediaWiki API."""
    exclude = exclude_urls or set()
    cleaned_entity = _strip_gaming_filler(query)
    if (not cleaned_entity or len(cleaned_entity) < 2) and "vct" in query.lower():
        cleaned_entity = "VALORANT Champions Tour"
    if not cleaned_entity or len(cleaned_entity) < 2:
        return None

    q_lower = query.lower()
    wikis = ["counterstrike", "valorant"] if any(k in q_lower for k in ("cs2", "counter-strike", "counter strike", "valve")) else ["valorant", "counterstrike"]
    headers = {
        "User-Agent": "CardinalChaosAutoposter/1.0 (https://github.com/sahadebjit13/cardinal-chaos-autoposter)",
        "Accept-Encoding": "gzip",
    }

    for wiki in wikis:
        cache_key = f"{wiki}:{cleaned_entity.lower()}"
        if cache_key in _LIQUIPEDIA_CACHE:
            cached = _LIQUIPEDIA_CACHE[cache_key]
            if cached and cached not in exclude:
                return cached
            continue
        try:
            sr = requests.get(
                f"https://liquipedia.net/{wiki}/api.php",
                params={"action": "query", "list": "search", "srsearch": cleaned_entity, "srlimit": 3, "format": "json"},
                headers=headers,
                timeout=timeout,
            )
            sr.raise_for_status()
            hits = (sr.json().get("query") or {}).get("search") or []
            entity_tokens = set(re.findall(r"[a-z0-9]+", _ascii_fold(cleaned_entity).lower()))
            chosen_title = None
            for hit in hits:
                title = str(hit.get("title", ""))
                title_tokens = set(re.findall(r"[a-z0-9]+", _ascii_fold(title).lower()))
                if entity_tokens and entity_tokens.issubset(title_tokens) and len(entity_tokens) >= max(1, len(title_tokens) * 0.5):
                    chosen_title = title
                    break
            if not chosen_title:
                _LIQUIPEDIA_CACHE[cache_key] = None
                continue

            pr = requests.get(
                f"https://liquipedia.net/{wiki}/api.php",
                params={"action": "parse", "page": chosen_title, "prop": "text", "section": 0, "format": "json"},
                headers=headers,
                timeout=timeout,
            )
            pr.raise_for_status()
            html = ((pr.json().get("parse") or {}).get("text") or {}).get("*", "")
            soup = BeautifulSoup(html, "html.parser")
            found_url: str | None = None
            for img in soup.select(".infobox-image img"):
                src = str(img.get("src") or "").strip()
                if not src:
                    continue
                low = src.lower()
                if low.endswith(".svg") or any(p in low for p in _LIQUIPEDIA_PLACEHOLDER_PATTERNS):
                    continue
                full_src = urljoin(f"https://liquipedia.net/{wiki}/", src)
                found_url = full_src
                break
            _LIQUIPEDIA_CACHE[cache_key] = found_url
            if found_url and found_url not in exclude:
                return found_url
        except Exception as exc:
            logger.debug("Liquipedia (%s) lookup failed for %r: %s", wiki, cleaned_entity, exc)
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


def _search_valorant_image(
    query: str,
    exclude_urls: set[str] | None = None,
    include_maps: bool = True,
) -> str | None:
    """Match specific Valorant agents, player cards, skin bundles, weapons, or maps via valorant-api.com."""
    q_lower = query.lower()
    exclude = exclude_urls or set()

    matched_agent_names: list[str] = []
    for agent in _get_valorant_endpoint("agents?isPlayableCharacter=true"):
        name = str(agent.get("displayName", "")).lower()
        aliases = [name] + (["kayo"] if name == "kay/o" else [])
        if any(_matches_phrase(alias, q_lower) for alias in aliases):
            matched_agent_names.append(name)
            img = agent.get("fullPortrait") or agent.get("displayIcon")
            if img and str(img) not in exclude:
                return str(img)

    # If the agent portrait was already used on an earlier beat, return official wide player cards of that agent
    if matched_agent_names:
        for card in _get_valorant_endpoint("playercards"):
            cname = str(card.get("displayName", "")).lower()
            if any(_matches_phrase(ag, cname) for ag in matched_agent_names):
                img = card.get("largeArt") or card.get("wideArt")
                if img and str(img) not in exclude:
                    return str(img)

    for bundle in _get_valorant_endpoint("bundles"):
        name = str(bundle.get("displayName", "")).lower()
        img = bundle.get("displayIcon") or bundle.get("displayIcon2")
        if name and len(name) > 3 and img and str(img) not in exclude and _matches_phrase(name, q_lower):
            return str(img)

    for weapon in _get_valorant_endpoint("weapons"):
        name = str(weapon.get("displayName", "")).lower()
        img = weapon.get("displayIcon")
        if name and len(name) > 3 and img and str(img) not in exclude and _matches_phrase(name, q_lower):
            return str(img)

    if include_maps:
        for gmap in _get_valorant_endpoint("maps"):
            name = str(gmap.get("displayName", "")).lower()
            if not (name and len(name) > 3 and _matches_phrase(name, q_lower)):
                continue
            for field_name in ("splash", "stylizedBackgroundImage", "premierBackgroundImage", "listViewIconTall"):
                img = gmap.get(field_name)
                if img and str(img) not in exclude:
                    return str(img)

    return None


def search_feature_image(
    query: str,
    exclude_urls: set[str] | None = None,
    allow_steam: bool = True,
    require_gaming: bool = True,
) -> str | None:
    """Find a topic-specific image: Valorant assets -> Liquipedia pro/org -> Valorant maps -> gaming Wikipedia -> Steam."""
    cleaned = " ".join(query.strip().split())
    if not cleaned:
        return None
    commons_allowed = any(k in cleaned.lower() for k in ("valorant", "vct", "riot", "esports"))
    return (
        _search_valorant_image(cleaned, exclude_urls=exclude_urls, include_maps=True)
        or _search_liquipedia_image(cleaned, exclude_urls=exclude_urls)
        or _search_wikipedia_image(cleaned, exclude_urls=exclude_urls, require_gaming=require_gaming)
        or (_search_steam_image(cleaned) if allow_steam else None)
        or (_search_wikimedia_commons_image(cleaned, exclude_urls=exclude_urls) if commons_allowed else None)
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
