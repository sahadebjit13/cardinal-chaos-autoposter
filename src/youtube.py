"""YouTube Data API v3 Shorts uploader modeled after the 9-Minute Breakdown channel uploader."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path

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
]


class YouTubePublishError(RuntimeError):
    """Raised when authenticating or uploading a YouTube Short fails."""


@dataclass(frozen=True)
class UploadResult:
    video_id: str
    url: str
    studio_url: str
    privacy_status: str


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
        cleaned = raw.lstrip("#").strip()[:30]
        if not cleaned or cleaned.lower() in seen:
            continue
        if len(clean_tags) >= 15 or total_chars + len(cleaned) > 450:
            break
        clean_tags.append(cleaned)
        seen.add(cleaned.lower())
        total_chars += len(cleaned)

    description = f"{package.full_caption}\n\n#Shorts"[:5000]
    return {
        "title": title[:100],
        "description": description,
        "tags": clean_tags,
    }


def _resolve_credentials_dir(credentials_dir: Path | str | None) -> Path:
    return Path(credentials_dir or os.environ.get("YOUTUBE_CREDENTIALS_DIR", "credentials"))


def get_youtube_auth_status(
    credentials_dir: Path | str = "credentials",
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


def run_oauth_login(credentials_dir: Path | str = "credentials") -> dict:
    """Run local InstalledAppFlow browser auth, save credentials/youtube_token.json, and print GitHub Secrets."""
    load_dotenv()
    cred_dir = _resolve_credentials_dir(credentials_dir)
    secrets_path = cred_dir / "client_secrets.json"
    token_path = cred_dir / "youtube_token.json"

    if secrets_path.exists():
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

    creds = flow.run_local_server(port=0, prompt="consent")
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

    def publish(self, video_path: Path, package: PostPackage) -> UploadResult:
        """Upload vertical MP4 to YouTube via resumable Data API v3 upload."""
        if not video_path.exists():
            raise YouTubePublishError(f"Video file not found: {video_path}")

        creds = self._get_credentials()
        youtube = build("youtube", "v3", credentials=creds)
        meta = build_youtube_metadata(package)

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

        actual_privacy = str((response.get("status") or {}).get("privacyStatus") or privacy)
        return UploadResult(
            video_id=video_id,
            url=f"https://www.youtube.com/shorts/{video_id}",
            studio_url=f"https://studio.youtube.com/video/{video_id}/edit",
            privacy_status=actual_privacy,
        )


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
