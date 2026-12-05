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
