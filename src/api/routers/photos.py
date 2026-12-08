import os

from fastapi import APIRouter

DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "data", "test")
)

router = APIRouter(prefix="/api", tags=["photos"])


@router.get("/photos")
async def list_photos():
    """Возвращает имена файлов из data/test для авто-заполнения фронтенда."""
    if not os.path.isdir(DATA_DIR):
        return {"photos": []}
    names = sorted(
        f
        for f in os.listdir(DATA_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )
    return {"photos": names}
