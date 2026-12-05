import asyncio
import logging

from arq.connections import ArqRedis

from adapters import photo_loaders
from core import schemas
from core.state import TaskStateManager
from ml import model

ml_model = model.ColorScoreModel()
adapter = photo_loaders.LocalPhotoLoader(base_dir="data/test")
logger = logging.getLogger(__name__)

logging.basicConfig(level=logging.DEBUG)


async def process_task(ctx, task_id: str, photo_ids: list[str]) -> None:
    """Runs the model for given task and saves results in Redis via core.state.TaskStateManager"""
    batch_size = 64
    num_processed = 0
    redis: ArqRedis = ctx["redis"]
    state_manager = TaskStateManager(redis)
    results: list[schemas.PhotoFeatures] = []
    failed_photos = []
    logging.debug(f"processing job {task_id}")
    for i in range(0, len(photo_ids), batch_size):
        logging.debug(f"starting batch {i}")
        await state_manager.set_state(
            task_id,
            schemas.TaskState(
                status="processing", progress=num_processed, failed_photos=failed_photos
            ),
        )
        batch_ids = photo_ids[i : i + batch_size]
        photos_batch, failed_ids = await adapter.load_photos(batch_ids)
        failed_photos.extend(failed_ids)
        batch_results, ml_failed_photos = await asyncio.to_thread(
            ml_model, photos_batch
        )
        num_processed += len(batch_ids)
        failed_photos.extend(ml_failed_photos)
        results.extend(batch_results)
    logging.debug(f"finishing job {task_id}")
    await state_manager.set_state(
        task_id,
        schemas.TaskState(
            status="done",
            progress=num_processed,
            failed_photos=failed_photos,
            results=results,
        ),
    )
