"""Official Meta Instagram Graph API publisher for single images and carousels."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Literal

import requests

from src.config import InstagramConfig

logger = logging.getLogger(__name__)


class InstagramPublishError(RuntimeError):
    """Raised when Meta Instagram Graph API returns an error or times out."""


class InstagramPublisher:
    """Publishes single-image posts and carousels via the official Instagram Graph API."""

    def __init__(
        self,
        config: InstagramConfig,
        ig_user_id: str | None = None,
        access_token: str | None = None,
    ):
        self.config = config
        self.ig_user_id = (ig_user_id or os.environ.get("IG_USER_ID", "")).strip()
        self.access_token = (access_token or os.environ.get("IG_ACCESS_TOKEN", "")).strip()
        if not self.ig_user_id or not self.access_token:
            raise InstagramPublishError(
                "IG_USER_ID and IG_ACCESS_TOKEN must be set to publish to Instagram."
            )
        api_host = os.environ.get("IG_API_HOST", "").strip()
        if not api_host:
            api_host = "graph.instagram.com" if self.access_token.startswith("IG") else "graph.facebook.com"
        self.base_url = f"https://{api_host}/{self.config.graph_api_version}"

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        data = {**payload, "access_token": self.access_token}
        resp = requests.post(url, data=data, timeout=30)
        if not resp.ok:
            raise InstagramPublishError(f"POST {path} failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        query = {**params, "access_token": self.access_token}
        resp = requests.get(url, params=query, timeout=30)
        if not resp.ok:
            raise InstagramPublishError(f"GET {path} failed ({resp.status_code}): {resp.text}")
        return resp.json()

    def _wait_for_container(self, container_id: str) -> None:
        deadline = time.monotonic() + self.config.container_poll_timeout_sec
        while time.monotonic() < deadline:
            status_resp = self._get(container_id, {"fields": "status_code,status"})
            status_code = status_resp.get("status_code")
            if status_code == "FINISHED":
                return
            if status_code in ("ERROR", "EXPIRED"):
                raise InstagramPublishError(
                    f"Media container {container_id} failed with status={status_resp}"
                )
            time.sleep(self.config.container_poll_interval_sec)
        raise InstagramPublishError(
            f"Timed out waiting for media container {container_id} to finish processing."
        )

    def _publish_container(self, container_id: str) -> str:
        self._wait_for_container(container_id)
        result = self._post(
            f"{self.ig_user_id}/media_publish",
            {"creation_id": container_id},
        )
        media_id = result.get("id")
        if not media_id:
            raise InstagramPublishError(f"media_publish response missing id: {result}")
        return str(media_id)

    def publish_single(self, image_url: str, caption: str) -> str:
        """Create and publish a single-image Instagram post."""
        created = self._post(
            f"{self.ig_user_id}/media",
            {"image_url": image_url, "caption": caption},
        )
        container_id = created.get("id")
        if not container_id:
            raise InstagramPublishError(f"Container creation missing id: {created}")
        logger.info("Created single media container %s", container_id)
        return self._publish_container(str(container_id))

    def publish_carousel(self, image_urls: list[str], caption: str) -> str:
        """Create child item containers, bundle into a carousel container, and publish."""
        if len(image_urls) < 2:
            if len(image_urls) == 1:
                return self.publish_single(image_urls[0], caption)
            raise InstagramPublishError("Carousel requires at least one image URL.")

        child_ids: list[str] = []
        for idx, url in enumerate(image_urls, start=1):
            created = self._post(
                f"{self.ig_user_id}/media",
                {"image_url": url, "is_carousel_item": "true"},
            )
            child_id = created.get("id")
            if not child_id:
                raise InstagramPublishError(f"Carousel child {idx} missing id: {created}")
            self._wait_for_container(str(child_id))
            child_ids.append(str(child_id))
            logger.info("Carousel child %d/%d ready (%s)", idx, len(image_urls), child_id)

        parent = self._post(
            f"{self.ig_user_id}/media",
            {
                "media_type": "CAROUSEL",
                "children": ",".join(child_ids),
                "caption": caption,
            },
        )
        parent_id = parent.get("id")
        if not parent_id:
            raise InstagramPublishError(f"Carousel parent creation missing id: {parent}")
        logger.info("Created carousel container %s", parent_id)
        return self._publish_container(str(parent_id))

    def publish(self, image_urls: list[str], caption: str) -> str:
        """Publish either a single image or carousel depending on slide count."""
        if len(image_urls) == 1:
            return self.publish_single(image_urls[0], caption)
        return self.publish_carousel(image_urls, caption)

    def publish_reel(
        self,
        video_url: str,
        caption: str,
        trial_strategy: Literal["MANUAL", "SS_PERFORMANCE"] | None = "MANUAL",
        share_to_feed: bool = True,
    ) -> str:
        """Create and publish an Instagram Reel (optionally as a Trial Reel)."""
        payload: dict[str, Any] = {
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption,
        }
        if trial_strategy:
            payload["trial_params"] = json.dumps({"graduation_strategy": trial_strategy})
        else:
            payload["share_to_feed"] = "true" if share_to_feed else "false"

        created = self._post(f"{self.ig_user_id}/media", payload)
        container_id = created.get("id")
        if not container_id:
            raise InstagramPublishError(f"Reel container creation missing id: {created}")
        logger.info("Created Reel container %s (trial=%s)", container_id, trial_strategy)
        return self._publish_container(str(container_id))

    def get_profile_username(self) -> str:
        """Return the Instagram handle (without @) for the connected IG_USER_ID."""
        info = self._get(self.ig_user_id, {"fields": "id,username"})
        return str(info.get("username") or "").lstrip("@").strip().lower()

    def _is_own_comment(self, comment_obj: dict[str, Any], my_username: str) -> bool:
        from_obj = comment_obj.get("from") or {}
        from_id = str(from_obj.get("id") or "").strip()
        from_user = str(from_obj.get("username") or comment_obj.get("username") or "").lstrip("@").strip().lower()
        return (bool(from_id) and from_id == self.ig_user_id) or (bool(my_username) and from_user == my_username)

    def list_unanswered_comments(self, max_media: int = 25) -> list[dict[str, Any]]:
        """List recent Instagram comments across media that this account has not replied to yet."""
        my_username = self.get_profile_username()
        media_resp = self._get(
            f"{self.ig_user_id}/media",
            {"fields": "id,permalink,caption,comments_count,timestamp", "limit": min(50, max(1, max_media))},
        )
        unanswered: list[dict[str, Any]] = []
        for item in media_resp.get("data", []):
            if not item.get("comments_count"):
                continue
            media_id = str(item.get("id") or "")
            permalink = str(item.get("permalink") or "")
            caption = str(item.get("caption") or "")
            c_resp = self._get(
                f"{media_id}/comments",
                {"fields": "id,text,username,from{id,username},timestamp,replies{id,text,username,from{id,username},timestamp}"},
            )
            for comment in c_resp.get("data", []):
                if self._is_own_comment(comment, my_username):
                    continue
                replies = (comment.get("replies") or {}).get("data") or []
                if any(self._is_own_comment(rep, my_username) for rep in replies):
                    continue
                cid = str(comment.get("id") or "")
                text = str(comment.get("text") or "").strip()
                if not (cid and text):
                    continue
                from_obj = comment.get("from") or {}
                author = str(from_obj.get("username") or comment.get("username") or "viewer")
                unanswered.append(
                    {
                        "platform": "instagram",
                        "comment_id": cid,
                        "media_id": media_id,
                        "permalink": permalink,
                        "post_title": caption.splitlines()[0][:120] if caption else permalink,
                        "post_context": caption[:800],
                        "author": author,
                        "text": text,
                        "other_replies": [
                            str(r.get("text") or "").strip() for r in replies if str(r.get("text") or "").strip()
                        ],
                    }
                )
        return unanswered

    def reply_to_comment(self, comment_id: str, message: str) -> str:
        """Reply to an Instagram comment (requires instagram_manage_comments permission)."""
        clean = " ".join(message.strip().split())
        if not clean:
            raise InstagramPublishError("Cannot post empty Instagram comment reply.")
        created = self._post(f"{comment_id}/replies", {"message": clean[:1000]})
        reply_id = created.get("id")
        if not reply_id:
            raise InstagramPublishError(f"Instagram comment reply missing id: {created}")
        return str(reply_id)

    def fetch_media_metrics(self, limit: int = 25) -> dict[str, dict[str, int]]:
        """Fetch views, likes, comments, shares, and saves across recent Instagram media."""
        resp = self._get(
            f"{self.ig_user_id}/media",
            {"fields": "id,like_count,comments_count,media_type", "limit": min(50, max(1, limit))},
        )
        metrics: dict[str, dict[str, int]] = {}
        for item in resp.get("data", []):
            mid = str(item.get("id") or "")
            if not mid:
                continue
            entry = {
                "views": 0,
                "likes": int(item.get("like_count") or 0),
                "comments": int(item.get("comments_count") or 0),
                "shares": 0,
                "saves": 0,
            }
            try:
                ins = self._get(f"{mid}/insights", {"metric": "views,shares,saved"})
                for m in ins.get("data", []):
                    name = str(m.get("name") or "")
                    vals = m.get("values") or []
                    val = int((vals[0] or {}).get("value") or 0) if vals else 0
                    if name == "views":
                        entry["views"] = val
                    elif name == "shares":
                        entry["shares"] = val
                    elif name == "saved":
                        entry["saves"] = val
            except Exception as exc:
                logger.debug("Instagram insights unavailable for %s: %s", mid, exc)
            metrics[mid] = entry
        return metrics
