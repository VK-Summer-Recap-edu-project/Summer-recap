import random
import time
from typing import Sequence

import numpy as np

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
        print("processing images...")
        num_failed = np.random.randint(1, len(images))
        failed_ids = np.random.choice(
            [img.id for img in images], num_failed, replace=False
        ).tolist()
        failed = [FailedPhoto(id=id, reason="mehhh") for id in failed_ids]
        time.sleep(random.random())
        return [
            PhotoFeatures(photo_id=img.id) for img in images if img.id not in failed_ids
        ], failed


class ColorScoreModel(BaseMLModel):
    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers

    # TODO: account for broken photos
    def _process_single(self, loaded_photo: LoadedPhoto) -> ColorScore:
        """Calculates red/blue scores"""

        arr = np.asarray(loaded_photo.bytes)

        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        red_score = float(np.maximum(0, r - np.maximum(g, b)).mean() / 255.0)
        blue_score = float(np.maximum(0, b - np.maximum(r, g)).mean() / 255.0)
        return ColorScore(
            photo_id=loaded_photo.id, red_score=red_score, blue_score=blue_score
        )

    def __call__(
        self, images: list[LoadedPhoto]
    ) -> tuple[list[ColorScore], list[FailedPhoto]]:
        # TODO: account for broken photos
        ...
