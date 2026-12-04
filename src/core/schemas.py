from typing import Literal, Optional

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


class TaskState(BaseModel):
    status: Literal["queued", "processing", "done"]
    progress: int
    # pydantic silently strips away subclass fields without SerializeAny
    results: Optional[list[SerializeAsAny[PhotoFeatures]]] = None
    failed_photos: list[FailedPhoto] = []
