"""Errors the API reports to clients as ``{"error": {"code", "message"}}``."""

from __future__ import annotations


class ApiError(Exception):
    """An expected failure with a message that is safe to show to the user."""

    status = 400
    code = "bad_request"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class ModelNotFound(ApiError):
    status = 404
    code = "model_not_found"


class ModelLoadFailed(ApiError):
    status = 500
    code = "model_load_failed"


class DownloadFailed(ApiError):
    status = 502
    code = "download_failed"


class ImageTooLarge(ApiError):
    status = 413
    code = "image_too_large"


class UnsupportedImage(ApiError):
    status = 415
    code = "unsupported_image"


class UnreadableImage(ApiError):
    status = 422
    code = "unreadable_image"
