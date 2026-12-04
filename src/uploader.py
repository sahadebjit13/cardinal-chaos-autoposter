"""Public HTTPS image hosting uploaders required by Meta Instagram Graph API."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

import requests


class UploadError(RuntimeError):
    """Raised when uploading a rendered image to public HTTPS storage fails."""


def _upload_to_cloudinary(image_path: Path, timeout: int = 30) -> str:
    cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME", "").strip()
    api_key = os.environ.get("CLOUDINARY_API_KEY", "").strip()
    api_secret = os.environ.get("CLOUDINARY_API_SECRET", "").strip()
    if not (cloud_name and api_key and api_secret):
        raise UploadError(
            "Cloudinary credentials missing. Set CLOUDINARY_CLOUD_NAME, "
            "CLOUDINARY_API_KEY, and CLOUDINARY_API_SECRET."
        )

    timestamp = str(int(time.time()))
    folder = "gaming-news-ig"
    to_sign = f"folder={folder}&timestamp={timestamp}{api_secret}"
    signature = hashlib.sha1(to_sign.encode("utf-8")).hexdigest()

    endpoint = f"https://api.cloudinary.com/v1_1/{cloud_name}/image/upload"
    with image_path.open("rb") as fh:
        resp = requests.post(
            endpoint,
            data={
                "api_key": api_key,
                "timestamp": timestamp,
                "folder": folder,
                "signature": signature,
            },
            files={"file": (image_path.name, fh, "image/jpeg")},
            timeout=timeout,
        )
    if not resp.ok:
        raise UploadError(f"Cloudinary upload failed ({resp.status_code}): {resp.text}")
    secure_url = resp.json().get("secure_url")
    if not secure_url:
        raise UploadError(f"Cloudinary response missing secure_url: {resp.text}")
    return str(secure_url)


def _upload_to_imgbb(image_path: Path, timeout: int = 30) -> str:
    api_key = os.environ.get("IMGBB_API_KEY", "").strip()
    if not api_key:
        raise UploadError("IMGBB_API_KEY is missing.")

    endpoint = "https://api.imgbb.com/1/upload"
    with image_path.open("rb") as fh:
        resp = requests.post(
            endpoint,
            params={"key": api_key, "expiration": 604800},
            files={"image": (image_path.name, fh, "image/jpeg")},
            timeout=timeout,
        )
    if not resp.ok:
        raise UploadError(f"ImgBB upload failed ({resp.status_code}): {resp.text}")
    data = resp.json().get("data") or {}
    url = data.get("url")
    if not url:
        raise UploadError(f"ImgBB response missing data.url: {resp.text}")
    return str(url)


def upload_slides(image_paths: list[Path]) -> list[str]:
    """Upload rendered slide files to a public HTTPS host and return their URLs in order."""
    host = os.environ.get("IMAGE_HOST", "cloudinary").strip().lower()
    if host == "cloudinary":
        uploader = _upload_to_cloudinary
    elif host == "imgbb":
        uploader = _upload_to_imgbb
    else:
        raise UploadError(f"Unsupported IMAGE_HOST '{host}'. Use 'cloudinary' or 'imgbb'.")

    return [uploader(path) for path in image_paths]
