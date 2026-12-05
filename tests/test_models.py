import io
import os
import random
from pathlib import Path

import pytest
from PIL import Image

from core import schemas
from ml import model

TEST_PHOTO_DIR = Path("data/test")


@pytest.fixture
async def sample_photos() -> list[schemas.LoadedPhoto]:
    photos = [
        Image.open(TEST_PHOTO_DIR / file)
        for file in os.listdir(TEST_PHOTO_DIR)
        if not file.startswith("corrupted")
    ]
    loaded_photos = []
    img_byte_arr = io.BytesIO()
    for photo in photos:
        photo.save(img_byte_arr, format="PNG")
        loaded_photos.append(
            schemas.LoadedPhoto(id=str(photo.filename), bytes=img_byte_arr.getvalue())
        )
    for i in range(random.randint(5, 10)):
        loaded_photos.append(schemas.LoadedPhoto(id=f"corrupted{i}", bytes=b"oops!"))
    return loaded_photos


@pytest.mark.parametrize("model", [model.DummyModel(), model.ColorScoreModel()])
def test_model_contract(
    model: model.BaseMLModel, sample_photos: list[schemas.LoadedPhoto]
):
    results, failed = model(sample_photos)

    assert len(results) + len(failed) == len(sample_photos)
    assert set([r.photo_id for r in results]) | set([f.id for f in failed]) == set(
        [p.id for p in sample_photos]
    )
    for r in results:
        schemas.PhotoFeatures.model_validate(r)
