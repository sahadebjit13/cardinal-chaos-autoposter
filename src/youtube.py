"""YouTube Shorts publisher supporting both Direct YouTube Data API v3 and Make/Zapier Webhooks."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlencode, urlparse
import webbrowser

from dotenv import load_dotenv
import requests

from src.agent import PostPackage
from src.config import YouTubeConfig

logger = logging.getLogger(__name__)

_OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
_OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_YT_RESUMABLE_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
_YT_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"


class YouTubePublishError(RuntimeError):
    """Raised when uploading a YouTube Short fails."""


def build_youtube_metadata(package: PostPackage) -> dict:
    """Build YouTube Shorts SEO title (<=100 chars), description, and tag list."""
    raw_title = package.headline.strip()
    suffix = " #Shorts"
    if "#shorts" not in raw_title.lower():
        max_head = 100 - len(suffix)
        if len(raw_title) > max_head:
            raw_title = raw_title[: max_head - 1].rstrip() + "…"
        title = f"{raw_title}{suffix}"
    else:
        title = raw_title[:100]

    clean_tags: list[str] = ["Valorant", "GamingNews", "Shorts"]
    seen = {t.lower() for t in clean_tags}
    total_chars = sum(len(t) for t in clean_tags)
    for raw in package.hashtags:
        cleaned = raw.lstrip("#").strip()
        if not cleaned or cleaned.lower() in seen:
            continue
        if total_chars + len(cleaned) > 450:
            break
        clean_tags.append(cleaned)
        seen.add(cleaned.lower())
        total_chars += len(cleaned)

    description = f"{package.full_caption}\n\n#Shorts"
    return {
        "title": title,
        "description": description,
        "tags": clean_tags,
    }


class YouTubePublisher:
    """Publishes vertical Reels as YouTube Shorts via Webhook or Direct YouTube Data API v3."""

    def __init__(
        self,
        config: YouTubeConfig,
        webhook_url: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        refresh_token: str | None = None,
    ):
        self.config = config
        self.webhook_url = (webhook_url or os.environ.get("YOUTUBE_WEBHOOK_URL", "")).strip()
        self.client_id = (client_id or os.environ.get("YOUTUBE_CLIENT_ID", "")).strip()
        self.client_secret = (client_secret or os.environ.get("YOUTUBE_CLIENT_SECRET", "")).strip()
        self.refresh_token = (refresh_token or os.environ.get("YOUTUBE_REFRESH_TOKEN", "")).strip()

    @property
    def has_webhook(self) -> bool:
        return bool(self.webhook_url)

    @property
    def has_direct_creds(self) -> bool:
        return bool(self.client_id and self.client_secret and self.refresh_token)

    def is_configured(self) -> bool:
        if not self.config.enabled:
            return False
        mode = self.config.mode.lower()
        if mode == "webhook":
            return self.has_webhook
        if mode == "direct":
            return self.has_direct_creds
        return self.has_webhook or self.has_direct_creds

    def _refresh_access_token(self) -> str:
        resp = requests.post(
            _OAUTH_TOKEN_URL,
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": self.refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=20,
        )
        if not resp.ok:
            raise YouTubePublishError(f"YouTube OAuth refresh failed ({resp.status_code}): {resp.text}")
        token = resp.json().get("access_token")
        if not token:
            raise YouTubePublishError(f"YouTube OAuth response missing access_token: {resp.text}")
        return str(token)

    def publish_via_webhook(self, video_url: str, package: PostPackage) -> str:
        """Send video URL + SEO metadata to Make / Zapier webhook."""
        if not self.has_webhook:
            raise YouTubePublishError("YOUTUBE_WEBHOOK_URL is not set.")
        meta = build_youtube_metadata(package)
        payload = {
            "video_url": video_url,
            "title": meta["title"],
            "description": meta["description"],
            "tags": meta["tags"],
            "category_id": self.config.category_id,
            "privacy_status": self.config.privacy_status,
            "source": package.article.source,
            "source_url": package.article.url,
        }
        resp = requests.post(self.webhook_url, json=payload, timeout=30)
        if not resp.ok:
            raise YouTubePublishError(f"YouTube webhook failed ({resp.status_code}): {resp.text}")
        try:
            body = resp.json()
            return str(body.get("id") or body.get("video_id") or "webhook_dispatched")
        except ValueError:
            return "webhook_dispatched"

    def publish_direct(self, video_path: Path, package: PostPackage) -> str:
        """Upload video directly to YouTube Data API v3 using OAuth2 resumable upload."""
        if not self.has_direct_creds:
            raise YouTubePublishError(
                "YOUTUBE_CLIENT_ID, YOUTUBE_CLIENT_SECRET, and YOUTUBE_REFRESH_TOKEN are required."
            )
        access_token = self._refresh_access_token()
        meta = build_youtube_metadata(package)
        file_size = video_path.stat().st_size

        metadata_body = {
            "snippet": {
                "title": meta["title"],
                "description": meta["description"],
                "tags": meta["tags"],
                "categoryId": self.config.category_id,
            },
            "status": {
                "privacyStatus": self.config.privacy_status,
                "selfDeclaredMadeForKids": self.config.made_for_kids,
            },
        }
        init_resp = requests.post(
            _YT_RESUMABLE_URL,
            params={"uploadType": "resumable", "part": "snippet,status"},
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Length": str(file_size),
                "X-Upload-Content-Type": "video/mp4",
            },
            json=metadata_body,
            timeout=30,
        )
        if not init_resp.ok:
            raise YouTubePublishError(
                f"YouTube upload init failed ({init_resp.status_code}): {init_resp.text}"
            )
        upload_url = init_resp.headers.get("Location")
        if not upload_url:
            raise YouTubePublishError("YouTube resumable upload response missing Location header.")

        with video_path.open("rb") as fh:
            put_resp = requests.put(
                upload_url,
                headers={"Content-Type": "video/mp4", "Content-Length": str(file_size)},
                data=fh,
                timeout=300,
            )
        if not put_resp.ok:
            raise YouTubePublishError(f"YouTube video upload failed ({put_resp.status_code}): {put_resp.text}")
        video_id = put_resp.json().get("id")
        if not video_id:
            raise YouTubePublishError(f"YouTube upload response missing video id: {put_resp.text}")
        return str(video_id)

    def publish(self, video_path: Path, video_url: str | None, package: PostPackage) -> str:
        """Publish to YouTube Shorts using configured mode (webhook or direct API)."""
        mode = self.config.mode.lower()
        if mode == "webhook":
            if not video_url:
                raise YouTubePublishError("Public video_url is required for webhook mode.")
            return self.publish_via_webhook(video_url, package)
        if mode == "direct":
            return self.publish_direct(video_path, package)

        # auto: prefer webhook if configured (avoids unverified-app Private lock), else direct
        if self.has_webhook and video_url:
            return self.publish_via_webhook(video_url, package)
        if self.has_direct_creds:
            return self.publish_direct(video_path, package)
        raise YouTubePublishError("No YouTube upload credentials or webhook URL configured.")


def run_interactive_oauth() -> None:
    """One-time local OAuth2 browser flow to obtain YOUTUBE_REFRESH_TOKEN."""
    load_dotenv()
    client_id = os.environ.get("YOUTUBE_CLIENT_ID", "").strip() or input("Enter YOUTUBE_CLIENT_ID: ").strip()
    client_secret = (
        os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
        or input("Enter YOUTUBE_CLIENT_SECRET: ").strip()
    )
    port = 8765
    redirect_uri = f"http://localhost:{port}/callback"
    auth_code_holder: dict[str, str] = {}
    done_event = threading.Event()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = parse_qs(urlparse(self.path).query)
            if "code" in query:
                auth_code_holder["code"] = query["code"][0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<h2>YouTube authorization complete! You can close this tab.</h2>")
                done_event.set()
            else:
                self.send_response(400)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    auth_url = f"{_OAUTH_AUTH_URL}?" + urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": _YT_UPLOAD_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
        }
    )
    print("\nOpen this URL in your browser to authorize your YouTube channel:\n", auth_url)
    webbrowser.open(auth_url)
    done_event.wait(timeout=180)
    server.shutdown()

    code = auth_code_holder.get("code")
    if not code:
        raise SystemExit("Timed out waiting for OAuth callback.")

    resp = requests.post(
        _OAUTH_TOKEN_URL,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=20,
    )
    resp.raise_for_status()
    refresh_token = resp.json().get("refresh_token")
    print("\nYOUTUBE_REFRESH_TOKEN:\n", refresh_token)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YouTube Shorts helper")
    parser.add_argument("--auth", action="store_true", help="Run interactive OAuth flow to get refresh token")
    args = parser.parse_args()
    if args.auth:
        run_interactive_oauth()
