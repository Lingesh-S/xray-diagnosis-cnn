"""Model discovery and inference behind the API.

This is a thin layer over the ``lungai`` package: decoding, prediction,
Grad-CAM and threshold handling all come from the existing modules.
"""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from lungai import pretrained
from lungai.api.errors import (
    DownloadFailed,
    ImageTooLarge,
    ModelLoadFailed,
    ModelNotFound,
    UnreadableImage,
    UnsupportedImage,
)
from lungai.api.schemas import Evaluation, Heatmap, ModelInfo, Prediction
from lungai.thresholds import load_threshold, threshold_path

logger = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
SIGNATURES = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")  # JPEG, PNG

# Architecture prefix of a model file -> readable name. Unknown files keep their own name.
ARCHITECTURES = {
    "custom_cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "efficientnetb0": "EfficientNetB0",
}


class LRUCache:
    """Keeps the most recently used values; callers handle locking."""

    def __init__(self, max_entries: int):
        self._max_entries = max_entries
        self._entries: OrderedDict[Hashable, Any] = OrderedDict()

    def get_or_create(self, key: Hashable, create: Callable[[], Any]) -> Any:
        if key not in self._entries:
            self._entries[key] = create()
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        self._entries.move_to_end(key)
        return self._entries[key]


@dataclass(frozen=True)
class Analysis:
    """Threshold-independent result of running one image through one model."""

    probability: float
    heatmap_png: bytes


def display_name(model_id: str) -> str:
    """``mobilenetv2_ft`` -> ``MobileNetV2 (fine-tuned)``; unknown files keep their name."""
    for prefix, name in ARCHITECTURES.items():
        if model_id == prefix:
            return name
        if model_id.startswith(f"{prefix}_"):
            suffix = model_id[len(prefix) + 1 :]
            return f"{name} ({'fine-tuned' if suffix == 'ft' else suffix.replace('_', ' ')})"
    return model_id


def check_image(raw: bytes) -> None:
    """Reject uploads that are too large or not JPEG/PNG before TensorFlow sees them."""
    if len(raw) > MAX_IMAGE_BYTES:
        raise ImageTooLarge(f"This image is larger than {MAX_IMAGE_BYTES // 2**20} MB.")
    if not raw.startswith(SIGNATURES):
        raise UnsupportedImage("This file is not a JPEG or PNG image.")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
    except Exception as exc:  # Pillow raises many types for damaged headers
        raise UnreadableImage("This image is damaged and could not be read.") from exc
    if width * height > MAX_IMAGE_PIXELS:
        raise ImageTooLarge(f"This image has more than {MAX_IMAGE_PIXELS // 10**6} megapixels.")


class InferenceService:
    """Finds models in a folder, keeps recent ones in memory and runs them."""

    def __init__(self, models_dir: Path, classes: list[str]):
        self.models_dir = models_dir
        self.classes = classes
        self._models = LRUCache(max_entries=2)
        self._analyses = LRUCache(max_entries=16)
        self._hashes = LRUCache(max_entries=32)
        self._inference_lock = threading.Lock()
        self._download_lock = threading.Lock()
        self._hash_lock = threading.Lock()

    def _model_paths(self) -> list[Path]:
        # Newest first, so a freshly trained or fine-tuned model is the default.
        paths = self.models_dir.glob("*.keras")
        return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)

    def list_models(self) -> list[ModelInfo]:
        return [self._describe(path) for path in self._model_paths()]

    def _describe(self, path: Path) -> ModelInfo:
        stat = path.stat()
        return ModelInfo(
            id=path.stem,
            name=display_name(path.stem),
            size_bytes=stat.st_size,
            modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc),
            default_threshold=load_threshold(path),
            threshold_tuned=threshold_path(path).exists(),
            evaluation=self._evaluation(path, stat.st_mtime),
        )

    def _evaluation(self, path: Path, mtime: float) -> Evaluation | None:
        """Published results, only for a file identical to the released one."""
        expected = pretrained.RELEASE_FILES.get(path.name)
        if expected is None:
            return None
        with self._hash_lock:
            actual = self._hashes.get_or_create((path, mtime), lambda: pretrained.sha256(path))
        return Evaluation(**pretrained.RELEASE_EVALUATION) if actual == expected else None

    def _find(self, model_id: str) -> Path:
        # Matching against the listing keeps client input out of file paths.
        for path in self._model_paths():
            if path.stem == model_id:
                return path
        raise ModelNotFound(f"There is no model called '{model_id}'.")

    def _load(self, path: Path, mtime: float):
        import tensorflow as tf

        def load():
            try:
                return tf.keras.models.load_model(path)
            except Exception as exc:
                logger.exception("Could not load %s", path)
                raise ModelLoadFailed(f"The model file '{path.name}' could not be loaded.") from exc

        return self._models.get_or_create((path, mtime), load)

    def _analyze(self, path: Path, mtime: float, raw: bytes) -> Analysis:
        import tensorflow as tf

        from lungai.data import decode_image
        from lungai.gradcam import compute_gradcam, overlay_heatmap

        model = self._load(path, mtime)
        try:
            image = decode_image(raw, tuple(model.input_shape[1:3])).numpy()
        except (tf.errors.InvalidArgumentError, ValueError) as exc:
            raise UnreadableImage("This image is damaged and could not be read.") from exc
        heatmap, probability = compute_gradcam(model, image)
        # alpha=1 gives the colour layer alone; the client blends it over the X-ray.
        colours = overlay_heatmap(image, heatmap, alpha=1.0)
        return Analysis(probability, tf.io.encode_png(colours).numpy())

    def predict(self, model_id: str, raw: bytes, threshold: float | None = None) -> Prediction:
        """Classify an encoded image and explain the score with Grad-CAM."""
        from lungai.predict import interpret

        check_image(raw)
        path = self._find(model_id)
        mtime = path.stat().st_mtime
        key = (path, mtime, hashlib.sha256(raw).digest())
        with self._inference_lock:
            analysis = self._analyses.get_or_create(key, lambda: self._analyze(path, mtime, raw))

        if threshold is None:
            threshold = load_threshold(path)
        probability = analysis.probability
        encoded = base64.b64encode(analysis.heatmap_png).decode("ascii")
        return Prediction(
            model_id=model_id,
            threshold=threshold,
            heatmap=Heatmap(
                image=f"data:image/png;base64,{encoded}",
                # compute_gradcam explains the class favoured at 0.5, whatever the threshold is.
                explains=interpret(probability, self.classes)["label"],
            ),
            **interpret(probability, self.classes, threshold),
        )

    def download_pretrained(self) -> list[ModelInfo]:
        with self._download_lock:
            try:
                pretrained.download_pretrained(self.models_dir)
            except Exception as exc:  # network error, checksum mismatch or full disk
                logger.exception("Pretrained model download failed")
                raise DownloadFailed(
                    "The pretrained model could not be downloaded. Check the connection and try again."
                ) from exc
        return self.list_models()

    def warm_up(self) -> None:
        """Load the default model ahead of the first request."""
        paths = self._model_paths()
        if not paths:
            return
        try:
            shape = (64, 64)
            buffer = io.BytesIO()
            Image.fromarray(np.zeros(shape, dtype=np.uint8)).save(buffer, format="PNG")
            self.predict(paths[0].stem, buffer.getvalue())
        except Exception:
            logger.exception("Warm-up failed; the model will be loaded on the first request")
