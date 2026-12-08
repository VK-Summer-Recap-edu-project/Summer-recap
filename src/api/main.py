import logging
import os
from contextlib import asynccontextmanager

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routers import photos, tasks

logging.basicConfig(level=logging.DEBUG)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.redis = await create_pool(RedisSettings(host="localhost", port=6379))
    yield
    await app.state.redis.close()


app = FastAPI(lifespan=lifespan)
app.include_router(tasks.router)
app.include_router(photos.router)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FRONTEND_DIR = os.path.join(BASE_DIR, "src", "frontend")
DATA_DIR = os.path.join(BASE_DIR, "data", "test")

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
app.mount("/photos", StaticFiles(directory=DATA_DIR), name="photos")


@app.get("/")
async def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))
