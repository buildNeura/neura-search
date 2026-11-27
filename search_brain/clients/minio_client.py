"""
MinIO source-snapshot store — mirrors factory_worker/dataset_export.py init.
Stores the cleaned source text so a citation always resolves (MH2). Used heavily
from M1 (lazy fallback); M0 only ensures the bucket exists.
"""
from __future__ import annotations

import io
from typing import Optional

from minio import Minio
from loguru import logger

from config import get_settings

settings = get_settings()
_client: Optional[Minio] = None


def get_client() -> Minio:
    global _client
    if _client is None:
        _client = Minio(
            endpoint=settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
    return _client


def ensure_bucket() -> None:
    client = get_client()
    bucket = settings.minio_bucket_sources
    try:
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            logger.info(f"MinIO bucket created: {bucket}")
    except Exception as e:  # pragma: no cover
        logger.warning(f"minio: ensure_bucket failed: {e}")


def put_text(object_key: str, text: str) -> str:
    data = text.encode("utf-8")
    get_client().put_object(
        settings.minio_bucket_sources,
        object_key,
        io.BytesIO(data),
        length=len(data),
        content_type="text/plain",
    )
    return object_key


def get_text(object_key: str) -> str:
    resp = get_client().get_object(settings.minio_bucket_sources, object_key)
    try:
        return resp.read().decode("utf-8")
    finally:
        resp.close()
        resp.release_conn()


def put_bytes(object_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
    """Store raw bytes (e.g. an uploaded original document/media) under the sources bucket."""
    get_client().put_object(
        settings.minio_bucket_sources,
        object_key,
        io.BytesIO(data),
        length=len(data),
        content_type=content_type or "application/octet-stream",
    )
    return object_key


def get_bytes(object_key: str) -> bytes:
    resp = get_client().get_object(settings.minio_bucket_sources, object_key)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()


def remove_object(object_key: str) -> None:
    """Delete one object from the sources bucket (snapshot-generation GC). MinIO's remove is
    idempotent — deleting a missing key is not an error."""
    get_client().remove_object(settings.minio_bucket_sources, object_key)
