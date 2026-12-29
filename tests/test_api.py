import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import CLASSES
from lungai import pretrained
from lungai.api import service as service_module
from lungai.api.app import create_app
from lungai.api.service import InferenceService, LRUCache, display_name
from lungai.data import decode_image
from lungai.gradcam import compute_gradcam, overlay_heatmap
from lungai.model import build_model
from lungai.predict import interpret
from lungai.pretrained import sha256
from lungai.thresholds import save_threshold


def encode(image_format="PNG", size=(48, 40)):
    pixels = np.random.default_rng(0).integers(0, 256, size=size[::-1], dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def model():
    return build_model("custom_cnn", image_size=(64, 64))


@pytest.fixture
def models_dir(tmp_path, model):
    folder = tmp_path / "models"
    folder.mkdir()
    model.save(folder / "custom_cnn.keras")
    return folder


def make_client(models_dir, web_dir=None):
    service = InferenceService(models_dir, CLASSES)
    return TestClient(create_app(service, web_dir or models_dir / "no-web"), raise_server_exceptions=False)


def predict(client, raw, model_id="custom_cnn", **data):
    return client.post(
        "/api/predictions", files={"file": ("x.png", raw)}, data={"model_id": model_id, **data}
    )


def test_interpret_threshold():
    assert interpret(0.7, CLASSES, 0.5) == {
        "label": "PNEUMONIA",
        "confidence": pytest.approx(0.7),
        "pneumonia_probability": 0.7,
    }
    result = interpret(0.7, CLASSES, 0.8)
    assert result["label"] == "NORMAL"
    assert result["confidence"] == pytest.approx(0.3)


def test_no_models(tmp_path):
    body = make_client(tmp_path).get("/api/models").json()
    assert body == {"models": [], "pretrained_release": pretrained.RELEASE_TAG}


def test_lists_models_newest_first_with_thresholds(models_dir):
    import os

    (models_dir / "efficientnetb0.keras").write_bytes(b"x")
    os.utime(models_dir / "efficientnetb0.keras", (1, 1))
    save_threshold(models_dir / "custom_cnn.keras", 0.72)

    newest, oldest = make_client(models_dir).get("/api/models").json()["models"]

    assert (newest["id"], newest["name"]) == ("custom_cnn", "Custom CNN")
    assert newest["default_threshold"] == pytest.approx(0.72)
    assert newest["threshold_tuned"] is True
    assert (oldest["name"], oldest["default_threshold"]) == ("EfficientNetB0", 0.5)
    assert oldest["threshold_tuned"] is False


def test_evaluation_only_for_the_released_file(models_dir, monkeypatch):
    path = models_dir / "custom_cnn.keras"
    monkeypatch.setattr(pretrained, "RELEASE_FILES", {path.name: sha256(path)})
    info = make_client(models_dir).get("/api/models").json()["models"][0]
    assert info["evaluation"] == pretrained.RELEASE_EVALUATION

    monkeypatch.setattr(pretrained, "RELEASE_FILES", {path.name: "0" * 64})
    info = make_client(models_dir).get("/api/models").json()["models"][0]
    assert info["evaluation"] is None


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_prediction_matches_the_package(models_dir, model, image_format):
    raw = encode(image_format)
    response = predict(make_client(models_dir), raw, threshold=0.3)

    image = decode_image(raw, (64, 64)).numpy()
    heatmap, prob = compute_gradcam(model, image)
    expected = interpret(prob, CLASSES, 0.3)
    body = response.json()
    assert response.status_code == 200
    assert body["label"] == expected["label"]
    assert body["confidence"] == pytest.approx(expected["confidence"], abs=1e-5)
    assert body["pneumonia_probability"] == pytest.approx(prob, abs=1e-5)
    assert body["heatmap"]["explains"] == interpret(prob, CLASSES)["label"]

    # Blending the colour layer in the browser gives the same picture as overlay_heatmap.
    png = base64.b64decode(body["heatmap"]["image"].removeprefix("data:image/png;base64,"))
    colours = np.asarray(Image.open(io.BytesIO(png)), dtype=np.float32)
    blended = 0.6 * image + 0.4 * colours
    assert np.abs(blended - overlay_heatmap(image, heatmap, alpha=0.4)).max() <= 2


def test_uses_tuned_threshold_by_default(models_dir):
    save_threshold(models_dir / "custom_cnn.keras", 0.72)
    assert predict(make_client(models_dir), encode()).json()["threshold"] == pytest.approx(0.72)


def test_rejected_requests(models_dir, monkeypatch):
    client = make_client(models_dir)
    cases = [
        (predict(client, encode(), model_id="../secret"), 404, "model_not_found"),
        (predict(client, b"not an image"), 415, "unsupported_image"),
        (predict(client, encode("GIF")), 415, "unsupported_image"),
        (predict(client, encode()[:60]), 422, "unreadable_image"),
        (predict(client, encode(), threshold=2), 422, "invalid_request"),
        (client.post("/api/predictions", data={"model_id": "custom_cnn"}), 422, "invalid_request"),
        (client.get("/api/unknown"), 404, "http_error"),
    ]
    monkeypatch.setattr(service_module, "MAX_IMAGE_PIXELS", 100)
    cases.append((predict(client, encode()), 413, "image_too_large"))
    monkeypatch.setattr(service_module, "MAX_IMAGE_BYTES", 100)
    cases.append((predict(client, encode()), 413, "image_too_large"))
    for response, status, code in cases:
        assert (response.status_code, response.json()["error"]["code"]) == (status, code)
        assert response.json()["error"]["message"]


def test_broken_model_file(models_dir):
    (models_dir / "broken.keras").write_bytes(b"nope")
    response = predict(make_client(models_dir), encode(), model_id="broken")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "model_load_failed"


def test_download_pretrained(tmp_path, model, monkeypatch):
    release = tmp_path / "release"
    release.mkdir()
    model.save(release / "mobilenetv2_ft.keras")
    save_threshold(release / "mobilenetv2_ft.keras", 0.81)
    monkeypatch.setattr(pretrained, "RELEASE_FILES", {p.name: sha256(p) for p in release.iterdir()})
    monkeypatch.setenv("LUNGAI_RELEASE_URL", release.as_uri())
    client = make_client(tmp_path / "models")

    downloaded = client.post("/api/models/pretrained").json()["models"][0]
    assert downloaded["name"] == "MobileNetV2 (fine-tuned)"
    assert downloaded["default_threshold"] == pytest.approx(0.81)

    monkeypatch.setitem(pretrained.RELEASE_FILES, "mobilenetv2_ft.keras", "0" * 64)
    response = client.post("/api/models/pretrained")
    assert (response.status_code, response.json()["error"]["code"]) == (502, "download_failed")


def test_serves_the_built_web_app(tmp_path):
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("<title>LungAI</title>")
    client = make_client(tmp_path, web)
    assert "LungAI" in client.get("/").text
    assert client.get("/api/health").json()["status"] == "ok"
    assert "npm run build" in make_client(tmp_path).get("/").text


def test_lru_cache_evicts_the_oldest():
    cache, created = LRUCache(2), []
    for key in ("a", "b", "a", "c", "a", "b"):
        cache.get_or_create(key, lambda k=key: created.append(k))
    assert created == ["a", "b", "c", "b"]


def test_display_name():
    assert display_name("efficientnetb0_ft") == "EfficientNetB0 (fine-tuned)"
    assert display_name("my_model") == "my_model"
