"""FastAPI application: JSON endpoints under ``/api`` and the built web app at ``/``.

Trained models are read from ``models/*.keras`` (override with the
``LUNGAI_MODELS_DIR`` environment variable).
"""

from __future__ import annotations

import mimetypes
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from lungai import __version__, pretrained
from lungai.api.errors import ApiError
from lungai.api.schemas import Health, ModelList, Prediction
from lungai.api.service import MAX_IMAGE_BYTES, InferenceService
from lungai.config import load_config

ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = ROOT / "frontend" / "dist"

# Windows can map .js to text/plain in its registry, and browsers refuse to run such scripts.
mimetypes.add_type("text/javascript", ".js")


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def default_service() -> InferenceService:
    config = load_config()
    models_dir = Path(os.environ.get("LUNGAI_MODELS_DIR", ROOT / config["train"]["output_dir"]))
    return InferenceService(models_dir, config["data"]["classes"])


def create_app(service: InferenceService | None = None, web_dir: Path = WEB_DIR) -> FastAPI:
    service = service or default_service()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        threading.Thread(target=service.warm_up, daemon=True).start()
        yield

    app = FastAPI(
        title="LungAI API",
        version=__version__,
        description="Chest X-ray pneumonia classification with Grad-CAM. Research use only.",
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )

    @app.exception_handler(ApiError)
    async def handle_api_error(_: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.status, exc.code, exc.message)

    @app.exception_handler(HTTPException)
    async def handle_http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return error_response(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0]
        return error_response(422, "invalid_request", f"{first['loc'][-1]}: {first['msg']}")

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        return error_response(500, "internal_error", "Something went wrong while handling this request.")

    # Plain ``def`` endpoints run in a worker thread, so inference never blocks the event loop.
    @app.get("/api/health")
    def health() -> Health:
        return Health(version=__version__)

    @app.get("/api/models")
    def list_models() -> ModelList:
        return ModelList(models=service.list_models(), pretrained_release=pretrained.RELEASE_TAG)

    @app.post("/api/models/pretrained")
    def download_pretrained() -> ModelList:
        """Download the released model into the models folder."""
        return ModelList(models=service.download_pretrained(), pretrained_release=pretrained.RELEASE_TAG)

    @app.post("/api/predictions")
    def predict(
        file: Annotated[UploadFile, File(description="Chest X-ray as JPEG or PNG.")],
        model_id: Annotated[str, Form()],
        threshold: Annotated[float | None, Form(ge=0.05, le=0.95)] = None,
    ) -> Prediction:
        """Classify one X-ray. Without ``threshold``, the model's tuned one is used."""
        raw = file.file.read(MAX_IMAGE_BYTES + 1)
        return service.predict(model_id, raw, threshold)

    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    else:

        @app.get("/", include_in_schema=False)
        def not_built() -> PlainTextResponse:
            return PlainTextResponse(
                "The web app is not built yet. Run `npm ci && npm run build` in frontend/, then restart."
            )

    return app


app = create_app()
