import numpy as np
import pytest

from conftest import CLASSES
from lungai.data import augmentation, class_weights, list_images, make_dataset, make_splits, patient_id


def test_list_images_labels(fake_dataset):
    split = list_images(fake_dataset / "test", CLASSES)
    assert len(split) == 10
    assert split.labels.count(0) == 4
    assert split.labels.count(1) == 6


def test_make_splits_pools_and_stratifies(fake_dataset):
    splits = make_splits(fake_dataset, CLASSES, val_fraction=0.25, seed=1)
    # 12 normal + 32 pneumonia pooled from train/ and val/
    assert len(splits["train"]) + len(splits["val"]) == 44
    assert len(splits["val"]) == 11
    assert splits["val"].labels.count(0) == 3  # stratified ~27% normal
    assert set(splits["train"].paths).isdisjoint(splits["val"].paths)
    assert len(splits["test"]) == 10


def test_make_splits_is_deterministic(fake_dataset):
    a = make_splits(fake_dataset, CLASSES, seed=7)
    b = make_splits(fake_dataset, CLASSES, seed=7)
    assert a["val"].paths == b["val"].paths


def test_make_splits_missing_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_splits(tmp_path, CLASSES)


def test_class_weights_upweight_minority():
    weights = class_weights([0] * 10 + [1] * 30)
    assert weights[0] > weights[1]
    assert weights[0] == pytest.approx(2.0)


@pytest.mark.parametrize("training", [False, True])
def test_make_dataset_shapes(fake_dataset, training):
    split = list_images(fake_dataset / "test", CLASSES)
    ds = make_dataset(split, (64, 64), batch_size=4, training=training)
    images, labels = next(iter(ds))
    assert images.shape == (4, 64, 64, 3)
    assert labels.shape == (4,)
    assert float(images.numpy().max()) <= 255.0 + 1e-3


@pytest.mark.parametrize("strength", ["light", "strong"])
def test_augmentation_keeps_shape_and_range(strength):
    images = np.random.default_rng(0).uniform(0, 255, size=(2, 32, 32, 3)).astype("float32")
    out = augmentation(strength)(images, training=True).numpy()
    assert out.shape == images.shape
    assert out.min() >= 0 and out.max() <= 255


def test_augmentation_rejects_unknown_strength():
    with pytest.raises(ValueError, match="Unknown augmentation"):
        augmentation("extreme")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("person12_bacteria_46.jpeg", "person12"),
        ("IM-0115-0001.jpeg", "IM-0115"),
        ("NORMAL2-IM-0501-0001-0002.jpeg", "NORMAL2-IM-0501"),
        ("other.png", "other"),
    ],
)
def test_patient_id(name, expected):
    assert patient_id(f"some/dir/{name}") == expected


def test_split_by_patient_keeps_patients_apart(tmp_path):
    for cls, pattern in (("NORMAL", "IM-{:04d}-{:04d}.jpeg"), ("PNEUMONIA", "person{}_virus_{}.jpeg")):
        folder = tmp_path / "train" / cls
        folder.mkdir(parents=True)
        for patient in range(20):
            for image in range(3):
                (folder / pattern.format(patient, image)).touch()
    splits = make_splits(tmp_path, CLASSES, val_fraction=0.2, by_patient=True)
    train_ids = {patient_id(p) for p in splits["train"].paths}
    val_ids = {patient_id(p) for p in splits["val"].paths}
    assert train_ids.isdisjoint(val_ids)
    assert len(splits["train"]) + len(splits["val"]) == 120
    assert set(splits["val"].labels) == {0, 1}
