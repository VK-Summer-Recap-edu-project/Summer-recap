import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from IPython.display import display
import numpy as np
from PIL import Image


class BaseModel:
    def __call__(self, images: list) -> list: ...


class DummyModel(BaseModel):
    def __call__(self, images: list) -> list:
        print("processing images...")
        time.sleep(random.random())
        return [
            {"foo": random.randint(1, 5), "bar": random.random()}
            for _ in range(len(images))
        ]

class ColorScoreModel(BaseModel):
    def __init__(self, max_workers: int = 8):
        self.max_workers = max_workers

    def _process_single(self, image: Path | str | Image.Image) -> dict[str, float] | None:
        """Вычисляет индекс красного и синего цвета для одного изображения."""
        try:
            if isinstance(image, (str, Path)):
                with Image.open(image) as img:
                    img.draft("RGB", (128, 128))
                    small = img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                    arr = np.asarray(small, dtype=np.int16)
            elif isinstance(image, Image.Image):
                small = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
                arr = np.asarray(small, dtype=np.int16)
            else:
                return None

            r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

            red_score = float(np.maximum(0, r - np.maximum(g, b)).mean() / 255.0)
            blue_score = float(np.maximum(0, b - np.maximum(r, g)).mean() / 255.0)
            return {"red_score": red_score, "blue_score": blue_score}
        except Exception as e:
            print(f"Ошибка при обработке {image}: {e}")
            return None

    def __call__(self, images: list) -> list[dict[str, float] | None]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            return list(executor.map(self._process_single, images))
