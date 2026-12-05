import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fakeredis import FakeAsyncRedis
from httpx import ASGITransport, AsyncClient

from api.main import app
from core import schemas
from core.state import TaskStateManager
from worker.worker import process_task


@pytest.fixture
async def fake_redis():
    redis = FakeAsyncRedis()

    # Mock ARQ's custom enqueue method
    redis.enqueue_job = AsyncMock(return_value=None)  # pyright: ignore[reportAttributeAccessIssue]

    yield redis
    await redis.aclose()


# 2. Setup the FastAPI test client with the mocked Redis
@pytest.fixture
async def client(fake_redis):
    # Override the app state so routers use the fake Redis
    app.state.redis = fake_redis

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# --- TESTS ---


@pytest.mark.asyncio
async def test_api_task_creation_and_polling(client, fake_redis):
    # 1. Test initiator
    post_response = await client.post(
        "/api/tasks", json={"photo_ids": ["img1.jpg", "img2.jpg"]}
    )
    assert post_response.status_code == 200

    task_id = post_response.json()["task_id"]
    assert task_id is not None

    # 2. Test progress polling
    get_response = await client.get(f"/api/tasks/{task_id}")
    assert get_response.status_code == 200

    state = get_response.json()
    assert state["status"] == "queued"
    assert state["progress"] == 0


@pytest.mark.asyncio
async def test_worker_fsm_transitions(fake_redis):
    task_id = "test-uuid-123"
    num_images = 10
    photo_ids = [f"img{i}.jpg" for i in range(num_images)]

    ctx = {"redis": fake_redis}
    manager = TaskStateManager(fake_redis)

    # Start the worker in the background
    worker_task = asyncio.create_task(process_task(ctx, task_id, photo_ids))

    # Wait for the first "processing" state
    await asyncio.sleep(0.1)

    mid_state = await manager.get_state(task_id)
    assert mid_state is not None
    assert mid_state.status in ("done", "processing")

    # Wait for the worker to finish, enforcing a strict timeout
    try:
        await asyncio.wait_for(worker_task, timeout=5.0)
    except asyncio.TimeoutError:
        pytest.fail("Worker timed out")

    # Assert the final state
    final_state = await manager.get_state(task_id)
    assert final_state is not None
    assert final_state.status == "done"
    assert final_state.progress == num_images


@pytest.mark.asyncio
async def test_worker_tracks_processed_and_failed_photos(fake_redis, monkeypatch):
    task_id = "test-mixed-photos"
    test_dir = Path("data/test")

    # Grab a couple of real photos from data/test + intentionally missing ones
    existing_photos = sorted(p.name for p in test_dir.iterdir() if p.is_file())[:2]
    assert existing_photos, "Expected at least 2 sample photos in data/test"

    missing_photos = ["definitely_missing_1.jpg", "definitely_missing_2.jpg"]
    photo_ids = existing_photos + missing_photos

    ctx = {"redis": fake_redis}
    manager = TaskStateManager(fake_redis)

    await asyncio.wait_for(process_task(ctx, task_id, photo_ids), timeout=10.0)

    final_state = await manager.get_state(task_id)
    assert final_state is not None
    assert final_state.status == "done"
    assert final_state.progress == len(photo_ids)

    succeeded_ids = {r.photo_id for r in (final_state.results or [])}
    failed_by_id = {f.id: f for f in final_state.failed_photos}

    # 1. Missing files must show up in failed_photos, not in results
    for missing_id in missing_photos:
        assert missing_id in failed_by_id
        assert missing_id not in succeeded_ids

    # 2. Existing files should succeed (unless ML itself marked one failed)
    for valid_id in existing_photos:
        assert (valid_id in succeeded_ids) ^ (valid_id in failed_by_id)

    # 3. Every requested photo must be accounted for with no overlap
    assert succeeded_ids.isdisjoint(failed_by_id.keys())
    assert succeeded_ids | set(failed_by_id.keys()) == set(photo_ids)
