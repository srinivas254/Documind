
import uuid
import numpy as np
import pytest

from unittest.mock import AsyncMock, MagicMock

from langchain_core.documents import Document
from fastembed import SparseEmbedding

from app.services import qdrant_service
from app.services.qdrant_service import store_points

from app.exceptions.myExceptions import (
    DocumentProcessingException,
    VectorProcessingException
)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def create_chunks(count=1):
    return [
        Document(
            page_content=f"Document content {i}",
            metadata={
                "source": f"test{i}.txt",
                "document_id": "12345"
            }
        )
        for i in range(count)
    ]


def create_dense_vectors(count=1):
    return [
        [0.1, 0.2, 0.3]
        for _ in range(count)
    ]


def create_sparse_vectors(count=1):
    return [
        SparseEmbedding(
            indices=np.array([1, 2, 3]),
            values=np.array([0.1, 0.2, 0.3])
        )
        for _ in range(count)
    ]


def mock_qdrant_client(monkeypatch, error=None):
    mock_client = MagicMock()
    mock_client.upsert = AsyncMock()

    if error:
        mock_client.upsert.side_effect = error

    monkeypatch.setattr(
        qdrant_service,
        "client",
        mock_client
    )

    return mock_client


# --------------------------------------------------
# 1. Successful point insertion
# --------------------------------------------------

@pytest.mark.asyncio
async def test_single_point_insertion(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    result = await store_points(
        create_chunks(1),
        create_dense_vectors(1),
        create_sparse_vectors(1)
    )

    assert result == ("Inserted 1 points successfully", 1)

    mock_client.upsert.assert_awaited_once()


@pytest.mark.asyncio
async def test_multiple_point_insertion(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    result = await store_points(
        create_chunks(3),
        create_dense_vectors(3),
        create_sparse_vectors(3)
    )

    assert result == ("Inserted 3 points successfully", 3)

    mock_client.upsert.assert_awaited_once()


# --------------------------------------------------
# 2. Input count validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_chunk_dense_count_mismatch(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    with pytest.raises(DocumentProcessingException):
        await store_points(
            create_chunks(2),
            create_dense_vectors(1),
            create_sparse_vectors(2)
        )

    mock_client.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_chunk_sparse_count_mismatch(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    with pytest.raises(DocumentProcessingException):
        await store_points(
            create_chunks(2),
            create_dense_vectors(2),
            create_sparse_vectors(1)
        )

    mock_client.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_dense_sparse_count_mismatch(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    with pytest.raises(DocumentProcessingException):
        await store_points(
            create_chunks(2),
            create_dense_vectors(1),
            create_sparse_vectors(2)
        )

    mock_client.upsert.assert_not_awaited()


# --------------------------------------------------
# 3. Empty input
# --------------------------------------------------

@pytest.mark.asyncio
async def test_empty_inputs(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    result = await store_points([], [], [])

    assert result == ("Inserted 0 points successfully", 0)

    mock_client.upsert.assert_awaited_once()


# --------------------------------------------------
# 4. Point construction and UUID validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_point_ids_are_valid_uuids(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    await store_points(
        create_chunks(3),
        create_dense_vectors(3),
        create_sparse_vectors(3)
    )

    points = mock_client.upsert.call_args.kwargs["points"]

    ids = [point.id for point in points]

    assert len(ids) == 3

    for point_id in ids:
        uuid.UUID(point_id)

    assert len(set(ids)) == 3


# --------------------------------------------------
# 5. Dense vector validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_dense_vector_mapping(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    dense_vectors = [[0.1, 0.2, 0.3]]

    await store_points(
        create_chunks(1),
        dense_vectors,
        create_sparse_vectors(1)
    )

    points = mock_client.upsert.call_args.kwargs["points"]

    assert points[0].vector[
        qdrant_service.DENSE_VECTOR_NAME
    ] == dense_vectors[0]


# --------------------------------------------------
# 6. Sparse vector validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_sparse_vector_mapping(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    sparse_vectors = create_sparse_vectors(1)

    await store_points(
        create_chunks(1),
        create_dense_vectors(1),
        sparse_vectors
    )

    points = mock_client.upsert.call_args.kwargs["points"]

    sparse = points[0].vector[
        qdrant_service.SPARSE_VECTOR_NAME
    ]

    assert sparse.indices == [1, 2, 3]
    assert sparse.values == [0.1, 0.2, 0.3]


# --------------------------------------------------
# 7. Payload validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_point_payload_preserved(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    chunks = create_chunks(1)

    await store_points(
        chunks,
        create_dense_vectors(1),
        create_sparse_vectors(1)
    )

    points = mock_client.upsert.call_args.kwargs["points"]

    assert points[0].payload["text"] == "Document content 0"

    assert points[0].payload["metadata"] == {
        "source": "test0.txt",
        "document_id": "12345"
    }


# --------------------------------------------------
# 8. Qdrant configuration validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_correct_collection_name(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    await store_points(
        create_chunks(1),
        create_dense_vectors(1),
        create_sparse_vectors(1)
    )

    mock_client.upsert.assert_awaited_once()

    assert (
        mock_client.upsert.call_args.kwargs["collection_name"]
        == qdrant_service.COLLECTION_NAME
    )


@pytest.mark.asyncio
async def test_upsert_timeout(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    await store_points(
        create_chunks(1),
        create_dense_vectors(1),
        create_sparse_vectors(1)
    )

    assert mock_client.upsert.call_args.kwargs["timeout"] == 120


@pytest.mark.asyncio
async def test_correct_points_passed_to_qdrant(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    await store_points(
        create_chunks(2),
        create_dense_vectors(2),
        create_sparse_vectors(2)
    )

    points = mock_client.upsert.call_args.kwargs["points"]

    assert len(points) == 2


# --------------------------------------------------
# 9. Point construction failures
# --------------------------------------------------

@pytest.mark.asyncio
async def test_point_construction_exception(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    original_exception = RuntimeError("Point construction failed")

    monkeypatch.setattr(
        qdrant_service.models,
        "PointStruct",
        MagicMock(side_effect=original_exception)
    )

    with pytest.raises(VectorProcessingException) as exc_info:
        await store_points(
            create_chunks(1),
            create_dense_vectors(1),
            create_sparse_vectors(1)
        )

    assert exc_info.value.__cause__ is original_exception

    mock_client.upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_sparse_conversion_exception(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    sparse = MagicMock()
    sparse.indices.tolist.side_effect = RuntimeError(
        "Sparse conversion failed"
    )

    with pytest.raises(VectorProcessingException):
        await store_points(
            create_chunks(1),
            create_dense_vectors(1),
            [sparse]
        )

    mock_client.upsert.assert_not_awaited()


# --------------------------------------------------
# 10. Qdrant upsert failures
# --------------------------------------------------

@pytest.mark.asyncio
async def test_qdrant_upsert_exception(monkeypatch):
    original_exception = ConnectionError(
        "Qdrant connection failed"
    )

    mock_client = mock_qdrant_client(
        monkeypatch,
        error=original_exception
    )

    with pytest.raises(VectorProcessingException) as exc_info:
        await store_points(
            create_chunks(1),
            create_dense_vectors(1),
            create_sparse_vectors(1)
        )

    assert exc_info.value.__cause__ is original_exception


@pytest.mark.asyncio
async def test_qdrant_upsert_called_once(monkeypatch):
    mock_client = mock_qdrant_client(monkeypatch)

    await store_points(
        create_chunks(2),
        create_dense_vectors(2),
        create_sparse_vectors(2)
    )

    mock_client.upsert.assert_awaited_once()


# --------------------------------------------------
# 11. Return value validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_successful_return_values(monkeypatch):
    mock_qdrant_client(monkeypatch)

    result = await store_points(
        create_chunks(5),
        create_dense_vectors(5),
        create_sparse_vectors(5)
    )

    message, count = result

    assert message == "Inserted 5 points successfully"
    assert count == 5
    assert isinstance(message, str)
    assert isinstance(count, int)
