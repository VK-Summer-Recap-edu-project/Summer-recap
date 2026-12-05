from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, SerializeAsAny


class LoadedPhoto(BaseModel):
    id: str
    bytes: bytes


class FailedPhoto(BaseModel):
    id: str
    reason: str


class PhotoFeatures(BaseModel):
    photo_id: str


class ColorScore(PhotoFeatures):
    red_score: float
    blue_score: float


# pydantic silently strips away subclass fields without this
AnyPhotoFeatures = Union[
    SerializeAsAny[PhotoFeatures],
    SerializeAsAny[ColorScore],
]


class TaskState(BaseModel):
    status: Literal["queued", "processing", "done"]
    progress: int
    results: Optional[list[AnyPhotoFeatures]] = None
    failed_photos: list[FailedPhoto] = []
