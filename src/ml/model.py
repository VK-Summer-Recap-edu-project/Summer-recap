import io
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from core.schemas import ColorScore, FailedPhoto, LoadedPhoto, PhotoFeatures


class BaseMLModel:
    def __call__(
        self, images: list[LoadedPhoto]
    ) -> tuple[Sequence[PhotoFeatures], list[FailedPhoto]]:
        """Returns inference results for a batch of photos

        Args:
            images (list[LoadedPhoto]): Loaded photos. NOT guaranteed to be valid photos, so errors must be handled.

        Returns:
            tuple[Sequence[PhotoFeatures], list[FailedPhoto]]: List of results for valid photos, then list of photos that inference failed on.
        """
        ...


class DummyModel(BaseMLModel):
    def __call__(
        self, images: list[LoadedPhoto]
    ) -> tuple[list[PhotoFeatures], list[FailedPhoto]]:
        if not images:
            return [], []

        print("processing images...")
        num_failed = np.random.randint(0, len(images))
        failed_ids = set(
            np.random.choice(
                [img.id for img in images], num_failed, replace=False
            ).tolist()
        )
        failed = [FailedPhoto(id=photo_id, reason="mehhh") for photo_id in failed_ids]
        time.sleep(random.random())
        return [
            PhotoFeatures(photo_id=img.id) for img in images if img.id not in failed_ids
        ], failed


class ColorScoreModel(BaseMLModel):
    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers

    def _process_single(self, loaded_photo: LoadedPhoto) -> ColorScore:
        """Decodes image bytes and calculates normalized red/blue scores."""
        with Image.open(io.BytesIO(loaded_photo.bytes)) as img:
            rgb_img = img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.float32)

        if arr.size == 0:
            raise ValueError("Decoded image is empty")

        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        red_score = float(np.maximum(0.0, r - np.maximum(g, b)).mean() / 255.0)
        blue_score = float(np.maximum(0.0, b - np.maximum(r, g)).mean() / 255.0)

        return ColorScore(
            photo_id=loaded_photo.id,
            red_score=red_score,
            blue_score=blue_score,
        )

    def _safe_process(self, loaded_photo: LoadedPhoto) -> ColorScore | FailedPhoto:
        try:
            return self._process_single(loaded_photo)
        except (UnidentifiedImageError, OSError, ValueError) as e:
            return FailedPhoto(id=loaded_photo.id, reason=f"Invalid image: {e}")
        except Exception as e:
            return FailedPhoto(id=loaded_photo.id, reason=f"Inference error: {e}")

    def __call__(
        self, images: list[LoadedPhoto]
    ) -> tuple[list[ColorScore], list[FailedPhoto]]:
        if not images:
            return [], []

        results: list[ColorScore] = []
        failed: list[FailedPhoto] = []

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for outcome in executor.map(self._safe_process, images):
                if isinstance(outcome, ColorScore):
                    results.append(outcome)
                else:
                    failed.append(outcome)

        return results, failed
