"""YouTube Data API v3 Shorts uploader modeled after the 9-Minute Breakdown channel uploader."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import webbrowser

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from src.agent import PostPackage
from src.config import YouTubeConfig

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]


class YouTubePublishError(RuntimeError):
    """Raised when authenticating or uploading a YouTube Short fails."""


@dataclass(frozen=True)
class UploadResult:
    video_id: str
    url: str
    studio_url: str
    privacy_status: str


def _trim_at_word(text: str, max_len: int) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= max_len:
        return clean
    clipped = clean[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if len(clipped) < max(12, max_len // 2):
        clipped = clean[: max_len - 1].rstrip()
    return clipped + "…"


def build_youtube_metadata(package: PostPackage, is_short: bool = True, related_longform_url: str | None = None) -> dict:
    """Build mobile-safe YouTube SEO title (<=60 chars for Shorts), description, and tag list."""
    raw_title = (getattr(package, "yt_title", "") or package.headline).strip()
    if is_short:
        suffix = " #Shorts"
        if "#shorts" not in raw_title.lower():
            base = _trim_at_word(raw_title, 60 - len(suffix))
            title = f"{base}{suffix}"
        else:
            title = _trim_at_word(raw_title, 60)
    else:
        title = _trim_at_word(raw_title, 65)

    clean_tags: list[str] = ["valorant", "shorts", "valorantupdates"] if is_short else ["valorant", "valorantupdates", "esports"]
    seen = {t.lower() for t in clean_tags}
    total_chars = sum(len(t) for t in clean_tags)
    for raw in package.hashtags:
        cleaned = raw.lstrip("#").strip()[:30]
        if not cleaned or cleaned.lower() in seen:
            continue
        if len(clean_tags) >= 15 or total_chars + len(cleaned) > 450:
            break
        clean_tags.append(cleaned)
        seen.add(cleaned.lower())
        total_chars += len(cleaned)

    base_caption = (package.caption or "").strip()
    longform_line = f"Watch the full weekly Valorant breakdown: {related_longform_url}" if (is_short and related_longform_url) else ""
    source_line = f"Source: {package.article.source}".strip() if package.article.source else ""
    yt_hashtags = "#valorant #shorts #valorantupdates" if is_short else "#valorant #valorantupdates #vct"
    description = "\n\n".join(p for p in (base_caption, longform_line, source_line, yt_hashtags) if p)[:5000]
    return {
        "title": title[:100],
        "description": description,
        "tags": clean_tags,
    }


def _resolve_credentials_dir(credentials_dir: Path | str | None) -> Path:
    return Path(credentials_dir or os.environ.get("YOUTUBE_CREDENTIALS_DIR", "credentials"))


def get_youtube_auth_status(
    credentials_dir: Path | str | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
    refresh_token: str | None = None,
) -> dict:
    """Inspect local token file or env OAuth credentials and return connected channel info."""
    cred_dir = _resolve_credentials_dir(credentials_dir)
    secrets_path = cred_dir / "client_secrets.json"
    token_path = cred_dir / "youtube_token.json"

    env_cid = (client_id if client_id is not None else os.environ.get("YOUTUBE_CLIENT_ID", "")).strip()
    env_csec = (client_secret if client_secret is not None else os.environ.get("YOUTUBE_CLIENT_SECRET", "")).strip()
    env_rtok = (refresh_token if refresh_token is not None else os.environ.get("YOUTUBE_REFRESH_TOKEN", "")).strip()

    has_secrets = secrets_path.exists() or bool(env_cid and env_csec)
    has_token = token_path.exists() or bool(env_rtok)
    valid = False
    channel_title = ""

    creds: Credentials | None = None
    try:
        if env_cid and env_csec and env_rtok:
            creds = Credentials(
                token=None,
                refresh_token=env_rtok,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=env_cid,
                client_secret=env_csec,
            )
            creds.refresh(Request())
        elif token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path))
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
                token_path.write_text(creds.to_json(), encoding="utf-8")

        valid = bool(creds and creds.valid)
        if valid and creds is not None:
            yt = build("youtube", "v3", credentials=creds)
            resp = yt.channels().list(part="snippet", mine=True).execute()
            items = resp.get("items") or []
            if items:
                channel_title = items[0]["snippet"].get("title", "")
    except Exception:
        valid = False

    return {
        "has_client_secrets": has_secrets,
        "has_token": has_token,
        "authenticated": valid,
        "channel_title": channel_title,
        "client_secrets_path": str(secrets_path),
        "youtube_token_path": str(token_path),
    }


def run_oauth_login(credentials_dir: Path | str | None = None) -> dict:
    """Run local InstalledAppFlow browser auth, save credentials/youtube_token.json, and print GitHub Secrets."""
    load_dotenv()
    cred_dir = _resolve_credentials_dir(credentials_dir)
    secrets_path = cred_dir / "client_secrets.json"
    token_path = cred_dir / "youtube_token.json"

    registered_web_uris: list[str] = []
    if secrets_path.exists():
        raw_secrets = json.loads(secrets_path.read_text(encoding="utf-8"))
        if "web" in raw_secrets:
            registered_web_uris = list(raw_secrets["web"].get("redirect_uris") or [])
        flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), SCOPES)
    else:
        client_id = os.environ.get("YOUTUBE_CLIENT_ID", "").strip() or input("Enter YOUTUBE_CLIENT_ID: ").strip()
        client_secret = (
            os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip()
            or input("Enter YOUTUBE_CLIENT_SECRET: ").strip()
        )
        client_config = {
            "installed": {
                "client_id": client_id,
                "client_secret": client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
                "redirect_uris": ["http://localhost"],
            }
        }
        flow = InstalledAppFlow.from_client_config(client_config, SCOPES)

    callback_result: dict[str, str] = {}

    class _OAuthCallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            query = parse_qs(urlparse(self.path).query)
            if "code" in query:
                callback_result["code"] = query["code"][0]
                callback_result["state"] = (query.get("state") or [""])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    b"<h2>YouTube authorization complete! You can close this tab and return to your assistant.</h2>"
                )
            elif "error" in query:
                callback_result["error"] = query["error"][0]
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(f"<h2>Authorization error: {callback_result['error']}</h2>".encode("utf-8"))
            else:
                # Ignore /favicon.ico or prefetch requests without terminating the listener
                self.send_response(204)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server: HTTPServer | None = None
    chosen_redirect_uri = ""
    if registered_web_uris:
        # Prefer non-busy ports first (e.g. 8766 before 8765) and localhost over 127.0.0.1
        ordered_uris = sorted(
            registered_web_uris,
            key=lambda u: (0 if urlparse(u).port != 8765 else 1, 0 if urlparse(u).hostname == "localhost" else 1),
        )
        for uri in ordered_uris:
            parsed = urlparse(uri)
            if parsed.hostname not in ("localhost", "127.0.0.1") or not parsed.port:
                continue
            try:
                server = HTTPServer(("127.0.0.1", parsed.port), _OAuthCallbackHandler)
                chosen_redirect_uri = uri
                break
            except OSError:
                continue
        if server is None:
            raise YouTubePublishError(
                f"Registered web OAuth callback port(s) {registered_web_uris} are already in use "
                "(e.g. by another local server on port 8765). Close it temporarily or add a second redirect URI "
                "(such as http://localhost:8766/callback) in Google Cloud Console."
            )
    else:
        server = HTTPServer(("127.0.0.1", 0), _OAuthCallbackHandler)
        chosen_redirect_uri = f"http://localhost:{server.server_port}/"

    try:
        flow.redirect_uri = chosen_redirect_uri
        auth_url, expected_state = flow.authorization_url(prompt="consent", access_type="offline")
        print(f"Please visit this URL to authorize this application: {auth_url}", flush=True)
        try:
            webbrowser.open(auth_url, new=1, autoraise=True)
        except Exception:
            pass

        while "code" not in callback_result and "error" not in callback_result:
            server.handle_request()
            if "code" in callback_result and callback_result.get("state") != expected_state:
                callback_result.clear()
    finally:
        server.server_close()

    if "error" in callback_result:
        raise YouTubePublishError(f"YouTube OAuth failed: {callback_result['error']}")

    flow.fetch_token(code=callback_result["code"])
    creds = flow.credentials
    cred_dir.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")

    token_data = json.loads(token_path.read_text(encoding="utf-8"))
    status = get_youtube_auth_status(cred_dir)
    print(f"\nSaved token to: {token_path}")
    if status.get("channel_title"):
        print(f"Connected YouTube channel: {status['channel_title']}")
    print("\nFor GitHub Actions Secrets, set:")
    print(f"  YOUTUBE_CLIENT_ID={token_data.get('client_id', '')}")
    print(f"  YOUTUBE_CLIENT_SECRET={token_data.get('client_secret', '')}")
    print(f"  YOUTUBE_REFRESH_TOKEN={token_data.get('refresh_token', '')}")
    return status


class YouTubePublisher:
    """Uploads vertical Reels as YouTube Shorts via the official YouTube Data API v3 SDK."""

    def __init__(
        self,
        config: YouTubeConfig,
        client_id: str | None = None,
        client_secret: str | None = None,
        refresh_token: str | None = None,
        credentials_dir: Path | str | None = None,
    ):
        self.config = config
        self.client_id = (client_id if client_id is not None else os.environ.get("YOUTUBE_CLIENT_ID", "")).strip()
        self.client_secret = (
            client_secret if client_secret is not None else os.environ.get("YOUTUBE_CLIENT_SECRET", "")
        ).strip()
        self.refresh_token = (
            refresh_token if refresh_token is not None else os.environ.get("YOUTUBE_REFRESH_TOKEN", "")
        ).strip()
        self.credentials_dir = _resolve_credentials_dir(credentials_dir or config.credentials_dir)

    @property
    def youtube_token_path(self) -> Path:
        return self.credentials_dir / "youtube_token.json"

    @property
    def has_env_creds(self) -> bool:
        return bool(self.client_id and self.client_secret and self.refresh_token)

    def is_configured(self) -> bool:
        return bool(self.config.enabled and (self.has_env_creds or self.youtube_token_path.exists()))

    def _get_credentials(self) -> Credentials:
        if self.has_env_creds:
            creds = Credentials(
                token=None,
                refresh_token=self.refresh_token,
                token_uri="https://oauth2.googleapis.com/token",
                client_id=self.client_id,
                client_secret=self.client_secret,
            )
            if not creds.valid:
                creds.refresh(Request())
            if not creds.valid:
                raise YouTubePublishError("YouTube OAuth token from environment variables is invalid.")
            return creds

        if self.youtube_token_path.exists():
            creds = Credentials.from_authorized_user_file(str(self.youtube_token_path))
            if creds.expired and creds.refresh_token:
                creds.refresh(Request())
                self.youtube_token_path.write_text(creds.to_json(), encoding="utf-8")
            if not creds.valid:
                raise YouTubePublishError("YouTube OAuth token file is invalid. Re-run `python -m src.youtube --auth`.")
            return creds

        raise YouTubePublishError(
            "YouTube credentials not found. Provide YOUTUBE_CLIENT_ID/YOUTUBE_CLIENT_SECRET/YOUTUBE_REFRESH_TOKEN "
            "or run `python -m src.youtube --auth` to create credentials/youtube_token.json."
        )

    def publish(
        self,
        video_path: Path,
        package: PostPackage,
        is_short: bool = True,
        thumbnail_path: Path | None = None,
        related_longform_url: str | None = None,
    ) -> UploadResult:
        """Upload vertical Short or horizontal video to YouTube via resumable Data API v3 upload."""
        if not video_path.exists():
            raise YouTubePublishError(f"Video file not found: {video_path}")

        creds = self._get_credentials()
        youtube = build("youtube", "v3", credentials=creds)
        meta = build_youtube_metadata(package, is_short=is_short, related_longform_url=related_longform_url)

        privacy = (self.config.privacy_status or "private").strip().lower()
        if privacy not in ("private", "unlisted", "public"):
            privacy = "private"

        body = {
            "snippet": {
                "title": meta["title"],
                "description": meta["description"],
                "tags": meta["tags"],
                "categoryId": self.config.category_id,
                "defaultLanguage": self.config.default_language,
            },
            "status": {
                "privacyStatus": privacy,
                "selfDeclaredMadeForKids": self.config.made_for_kids,
            },
        }
        media = MediaFileUpload(
            str(video_path),
            mimetype="video/mp4",
            chunksize=8 * 1024 * 1024,
            resumable=True,
        )
        request = youtube.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media,
        )
        response = None
        while response is None:
            _, response = request.next_chunk()

        video_id = str(response.get("id") or "")
        if not video_id:
            raise YouTubePublishError(f"YouTube upload response missing video id: {response}")

        if thumbnail_path and thumbnail_path.exists():
            try:
                thumb_media = MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg")
                youtube.thumbnails().set(videoId=video_id, media_body=thumb_media).execute()
            except Exception as exc:
                logger.warning("Could not upload YouTube custom thumbnail for %s: %s", video_id, exc)

        if self.config.post_opening_comment:
            debate_q = (getattr(package, "debate_question", "") or "").strip()
            if not debate_q and package.reel_beats:
                last_line = package.reel_beats[-1].narration.strip()
                if "?" in last_line:
                    debate_q = last_line
            if debate_q:
                try:
                    self.post_opening_comment(video_id, debate_q, youtube=youtube)
                except Exception as exc:
                    logger.warning("Opening debate comment warning for %s: %s", video_id, exc)

        actual_privacy = str((response.get("status") or {}).get("privacyStatus") or privacy)
        url = f"https://www.youtube.com/shorts/{video_id}" if is_short else f"https://www.youtube.com/watch?v={video_id}"
        return UploadResult(
            video_id=video_id,
            url=url,
            studio_url=f"https://studio.youtube.com/video/{video_id}/edit",
            privacy_status=actual_privacy,
        )

    def post_opening_comment(self, video_id: str, comment_text: str, youtube=None) -> str | None:
        """Post an engaging opening debate question comment on a newly uploaded video."""
        clean = " ".join(comment_text.strip().split())
        if not (video_id and clean):
            return None
        yt = youtube or build("youtube", "v3", credentials=self._get_credentials())
        ch_resp = yt.channels().list(part="id", mine=True).execute()
        items = ch_resp.get("items") or []
        if not items:
            return None
        channel_id = str(items[0]["id"])
        resp = yt.commentThreads().insert(
            part="snippet",
            body={
                "snippet": {
                    "channelId": channel_id,
                    "videoId": video_id,
                    "topLevelComment": {"snippet": {"textOriginal": clean[:2000]}},
                }
            },
        ).execute()
        return str(resp.get("id") or "")

    def fetch_video_metrics(self, video_ids: list[str]) -> dict[str, dict[str, int]]:
        """Fetch views, likes, and comments counts for a batch of YouTube video IDs."""
        clean_ids = [vid.strip() for vid in video_ids if vid and vid.strip()]
        if not clean_ids:
            return {}
        yt = build("youtube", "v3", credentials=self._get_credentials())
        metrics: dict[str, dict[str, int]] = {}
        for i in range(0, len(clean_ids), 50):
            chunk = clean_ids[i : i + 50]
            resp = yt.videos().list(part="statistics", id=",".join(chunk)).execute()
            for item in resp.get("items", []):
                stats = item.get("statistics") or {}
                metrics[str(item["id"])] = {
                    "views": int(stats.get("viewCount") or 0),
                    "likes": int(stats.get("likeCount") or 0),
                    "comments": int(stats.get("commentCount") or 0),
                }
        return metrics

    def list_unanswered_comments(self, max_videos: int = 25) -> list[dict]:
        """Return top-level YouTube comments across channel uploads that the channel hasn't replied to yet."""
        creds = self._get_credentials()
        youtube = build("youtube", "v3", credentials=creds)
        ch_resp = youtube.channels().list(part="contentDetails,snippet", mine=True).execute()
        ch_items = ch_resp.get("items") or []
        if not ch_items:
            return []
        channel_id = str(ch_items[0]["id"])
        uploads_id = (ch_items[0].get("contentDetails") or {}).get("relatedPlaylists", {}).get("uploads")
        if not uploads_id:
            return []

        pl_resp = youtube.playlistItems().list(
            part="snippet,contentDetails",
            playlistId=uploads_id,
            maxResults=min(50, max(1, max_videos)),
        ).execute()

        unanswered: list[dict] = []
        for item in pl_resp.get("items", []):
            vid = str((item.get("contentDetails") or {}).get("videoId") or "")
            if not vid:
                continue
            vtitle = str((item.get("snippet") or {}).get("title") or "")
            vdesc = str((item.get("snippet") or {}).get("description") or "")
            try:
                ct_resp = youtube.commentThreads().list(
                    part="snippet,replies",
                    videoId=vid,
                    maxResults=100,
                    textFormat="plainText",
                ).execute()
            except Exception as exc:
                logger.warning("Could not fetch comments for YouTube video %s (%s): %s", vid, vtitle[:40], exc)
                continue

            for thread in ct_resp.get("items", []):
                top = (thread.get("snippet") or {}).get("topLevelComment") or {}
                top_snip = top.get("snippet") or {}
                top_author_id = str((top_snip.get("authorChannelId") or {}).get("value") or "")
                if top_author_id == channel_id:
                    continue

                replies = list((thread.get("replies") or {}).get("comments") or [])
                total_replies = int((thread.get("snippet") or {}).get("totalReplyCount") or 0)
                if total_replies > len(replies):
                    c_resp = youtube.comments().list(
                        part="snippet",
                        parentId=str(top.get("id") or thread.get("id")),
                        maxResults=100,
                        textFormat="plainText",
                    ).execute()
                    replies = list(c_resp.get("items") or replies)

                already_replied = any(
                    str(((r.get("snippet") or {}).get("authorChannelId") or {}).get("value") or "") == channel_id
                    for r in replies
                )
                if already_replied:
                    continue

                comment_id = str(top.get("id") or thread.get("id") or "")
                text = str(top_snip.get("textDisplay") or "").strip()
                if not (comment_id and text):
                    continue
                unanswered.append(
                    {
                        "platform": "youtube",
                        "comment_id": comment_id,
                        "video_id": vid,
                        "post_title": vtitle,
                        "post_context": vdesc[:800],
                        "author": str(top_snip.get("authorDisplayName") or "viewer"),
                        "text": text,
                        "other_replies": [
                            str((r.get("snippet") or {}).get("textDisplay") or "").strip()
                            for r in replies
                            if str((r.get("snippet") or {}).get("textDisplay") or "").strip()
                        ],
                    }
                )
        return unanswered

    def reply_to_comment(self, parent_comment_id: str, text: str) -> str:
        """Post a reply under a YouTube top-level comment and return the created reply ID."""
        clean = " ".join(text.strip().split())
        if not clean:
            raise YouTubePublishError("Cannot post empty YouTube comment reply.")
        creds = self._get_credentials()
        youtube = build("youtube", "v3", credentials=creds)
        resp = youtube.comments().insert(
            part="snippet",
            body={
                "snippet": {
                    "parentId": parent_comment_id,
                    "textOriginal": clean[:2000],
                }
            },
        ).execute()
        return str(resp.get("id") or "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YouTube Data API v3 helper")
    parser.add_argument("--auth", action="store_true", help="Authorize YouTube channel via local browser OAuth flow")
    parser.add_argument("--status", action="store_true", help="Check current YouTube auth status and channel")
    args = parser.parse_args()
    if args.auth:
        run_oauth_login()
    elif args.status:
        load_dotenv()
        print(json.dumps(get_youtube_auth_status(), indent=2))
