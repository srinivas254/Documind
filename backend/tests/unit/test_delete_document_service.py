
import pytest

from unittest.mock import MagicMock, AsyncMock

from qdrant_client import models

from app.services import delete_document_service
from app.services.delete_document_service import delete_document_points
from app.exceptions.myExceptions import QdrantDeletionException


@pytest.fixture
def mock_qdrant_client(monkeypatch):
    mock_client = MagicMock()
    mock_client.delete = AsyncMock()

    monkeypatch.setattr(
        delete_document_service,
        "client",
        mock_client
    )

    return mock_client


@pytest.fixture
def document_id():
    return "test-document-123"


# 1. Successful deletion
@pytest.mark.asyncio
async def test_delete_document_points_success(
    mock_qdrant_client,
    document_id
):
    result = await delete_document_points(document_id)

    assert result == document_id


# 2. Verify Qdrant delete is awaited exactly once
@pytest.mark.asyncio
async def test_qdrant_delete_called_once(
    mock_qdrant_client,
    document_id
):
    await delete_document_points(document_id)

    mock_qdrant_client.delete.assert_awaited_once()


# 3. Verify correct collection name
@pytest.mark.asyncio
async def test_correct_collection_name(
    mock_qdrant_client,
    document_id
):
    await delete_document_points(document_id)

    kwargs = mock_qdrant_client.delete.call_args.kwargs

    assert kwargs["collection_name"] == delete_document_service.COLLECTION_NAME


# 4. Verify document ID filter
@pytest.mark.asyncio
async def test_correct_document_id_filter(
    mock_qdrant_client,
    document_id
):
    await delete_document_points(document_id)

    selector = mock_qdrant_client.delete.call_args.kwargs[
        "points_selector"
    ]

    assert isinstance(selector, models.FilterSelector)

    query_filter = selector.filter

    assert isinstance(query_filter, models.Filter)
    assert len(query_filter.must) == 1

    condition = query_filter.must[0]

    assert isinstance(condition, models.FieldCondition)
    assert condition.key == "metadata.document_id"
    assert condition.match.value == document_id


# 5. Verify wait is enabled
@pytest.mark.asyncio
async def test_delete_wait_enabled(
    mock_qdrant_client,
    document_id
):
    await delete_document_points(document_id)

    kwargs = mock_qdrant_client.delete.call_args.kwargs

    assert kwargs["wait"] is True


# 6. Verify points selector type
@pytest.mark.asyncio
async def test_correct_points_selector_type(
    mock_qdrant_client,
    document_id
):
    await delete_document_points(document_id)

    selector = mock_qdrant_client.delete.call_args.kwargs[
        "points_selector"
    ]

    assert isinstance(selector, models.FilterSelector)


# 7. Empty document ID
@pytest.mark.asyncio
async def test_empty_document_id(mock_qdrant_client):

    result = await delete_document_points("")

    assert result == ""

    selector = mock_qdrant_client.delete.call_args.kwargs[
        "points_selector"
    ]

    assert selector.filter.must[0].match.value == ""


# 8. Qdrant deletion failure
@pytest.mark.asyncio
async def test_qdrant_deletion_failure(
    mock_qdrant_client,
    document_id
):
    mock_qdrant_client.delete.side_effect = Exception(
        "Qdrant connection failed"
    )

    with pytest.raises(QdrantDeletionException) as exc_info:
        await delete_document_points(document_id)

    assert isinstance(exc_info.value.__cause__, Exception)
    mock_qdrant_client.delete.assert_awaited_once()


# 9. Verify original exception is preserved
@pytest.mark.asyncio
async def test_qdrant_exception_chaining(
    mock_qdrant_client,
    document_id
):
    original_exception = RuntimeError("Connection timeout")

    mock_qdrant_client.delete.side_effect = original_exception

    with pytest.raises(QdrantDeletionException) as exc_info:
        await delete_document_points(document_id)

    assert exc_info.value.__cause__ is original_exception
