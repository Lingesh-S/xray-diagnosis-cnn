"""Response bodies of the API."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class Evaluation(BaseModel):
    """Test-set results of the released model."""

    test_images: int
    accuracy: float
    recall: float
    specificity: float
    roc_auc: float


class ModelInfo(BaseModel):
    id: str = Field(description="File name in the models folder, without `.keras`.")
    name: str = Field(description="Readable name.")
    size_bytes: int
    modified_at: datetime
    default_threshold: float = Field(description="Tuned threshold saved with the model, else 0.5.")
    threshold_tuned: bool
    evaluation: Evaluation | None = None


class ModelList(BaseModel):
    """Available models, newest first."""

    models: list[ModelInfo]
    pretrained_release: str


class Heatmap(BaseModel):
    image: str = Field(
        description="Colour-mapped Grad-CAM as a PNG data URL, meant to be laid over the X-ray."
    )
    explains: str = Field(description="Class whose score the heatmap explains.")


class Prediction(BaseModel):
    model_id: str
    label: str
    confidence: float
    pneumonia_probability: float
    threshold: float
    heatmap: Heatmap


class Health(BaseModel):
    status: str = "ok"
    version: str
