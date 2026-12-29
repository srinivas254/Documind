import pytest
import pytest_asyncio

from sqlalchemy.ext.asyncio import (
    create_async_engine,
    async_sessionmaker,
)

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from httpx import AsyncClient, ASGITransport

from app.database.config import Base, get_db
from app.models.qdrant_model import my_test_db_url
from app.main import app
from qdrant_client import models

from app.models.qdrant_model import (
    client as qdrant_test_client,
    TEST_COLLECTION_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
)


# 1. Test database engine
@pytest_asyncio.fixture
async def test_engine():

    engine = create_async_engine(my_test_db_url, echo=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

    await engine.dispose()


# 2. Test database session factory
@pytest_asyncio.fixture
async def test_session_factory(test_engine):
    return async_sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )


# 3. Override FastAPI database dependency
@pytest.fixture
def override_get_db(test_session_factory):

    async def _override_get_db():

        async with test_session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = _override_get_db

    yield

    app.dependency_overrides.pop(get_db, None)


@pytest_asyncio.fixture(scope="function")
async def test_qdrant_collection():

    exists = await qdrant_test_client.collection_exists(
        TEST_COLLECTION_NAME
    )

    if not exists:
        pytest.fail(
            f"Cannot connect: Qdrant collection "
            f"'{TEST_COLLECTION_NAME}' does not exist."
        )

    yield


# 4. HTTP test client
@pytest_asyncio.fixture
async def client(override_get_db, test_qdrant_collection):

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as test_client:

        yield test_client
