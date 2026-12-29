
import pytest
import numpy as np

from unittest.mock import MagicMock, AsyncMock

from fastembed import SparseEmbedding
from qdrant_client import models

from app.services import sparse_retrieval_service
from app.services.sparse_retrieval_service import retrieve_sparse_chunks
from app.exceptions.myExceptions import SparseRetrievalException


@pytest.fixture
def mock_qdrant_client(monkeypatch):
    mock_client = MagicMock()
    mock_client.query_points = AsyncMock()

    monkeypatch.setattr(
        sparse_retrieval_service,
        "client",
        mock_client
    )

    return mock_client


@pytest.fixture
def sample_sparse_vector():
    return SparseEmbedding(
        indices=np.array([1, 5, 10]),
        values=np.array([0.2, 0.5, 0.8])
    )


@pytest.fixture
def sample_results():
    return MagicMock(
        points=[
            MagicMock(id="point-1", payload={"text": "First chunk"}),
            MagicMock(id="point-2", payload={"text": "Second chunk"})
        ]
    )


# 1. Successful retrieval without document ID
@pytest.mark.asyncio
async def test_retrieve_sparse_chunks_success(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    result = await retrieve_sparse_chunks(sample_sparse_vector)

    assert result == sample_results.points


# 2. Successful retrieval with document ID
@pytest.mark.asyncio
async def test_retrieve_sparse_chunks_with_document_id(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    document_id = "test-document-id"

    result = await retrieve_sparse_chunks(
        sample_sparse_vector,
        document_id
    )

    assert result == sample_results.points

    query_filter = mock_qdrant_client.query_points.call_args.kwargs[
        "query_filter"
    ]

    assert isinstance(query_filter, models.Filter)
    assert query_filter.must[0].key == "metadata.document_id"
    assert query_filter.must[0].match.value == document_id


# 3. No filter when document ID is None
@pytest.mark.asyncio
async def test_no_filter_when_document_id_is_none(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_sparse_chunks(sample_sparse_vector)

    query_filter = mock_qdrant_client.query_points.call_args.kwargs[
        "query_filter"
    ]

    assert query_filter is None


# 4. No filter when document ID is empty
@pytest.mark.asyncio
async def test_no_filter_when_document_id_is_empty(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_sparse_chunks(sample_sparse_vector, "")

    query_filter = mock_qdrant_client.query_points.call_args.kwargs[
        "query_filter"
    ]

    assert query_filter is None


# 5. Verify collection name
@pytest.mark.asyncio
async def test_correct_collection_name(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_sparse_chunks(sample_sparse_vector)

    kwargs = mock_qdrant_client.query_points.call_args.kwargs

    assert kwargs["collection_name"] == sparse_retrieval_service.COLLECTION_NAME


# 6. Verify sparse vector conversion
@pytest.mark.asyncio
async def test_sparse_vector_conversion(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_sparse_chunks(sample_sparse_vector)

    query = mock_qdrant_client.query_points.call_args.kwargs["query"]

    assert isinstance(query, models.SparseVector)
    assert query.indices == [1, 5, 10]
    assert query.values == [0.2, 0.5, 0.8]


# 7. Verify sparse vector configuration
@pytest.mark.asyncio
async def test_correct_sparse_vector_configuration(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_sparse_chunks(sample_sparse_vector)

    kwargs = mock_qdrant_client.query_points.call_args.kwargs

    assert kwargs["using"] == sparse_retrieval_service.SPARSE_VECTOR_NAME


# 8. Verify retrieval limit and payload configuration
@pytest.mark.asyncio
async def test_correct_retrieval_configuration(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_sparse_chunks(sample_sparse_vector)

    kwargs = mock_qdrant_client.query_points.call_args.kwargs

    assert kwargs["limit"] == sparse_retrieval_service.TOP_K
    assert kwargs["with_payload"] is True


# 9. Verify Qdrant is called exactly once
@pytest.mark.asyncio
async def test_query_points_called_once(
    mock_qdrant_client,
    sample_sparse_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_sparse_chunks(sample_sparse_vector)

    mock_qdrant_client.query_points.assert_awaited_once()


# 10. Empty retrieval results
@pytest.mark.asyncio
async def test_empty_retrieval_results(
    mock_qdrant_client,
    sample_sparse_vector
):
    mock_qdrant_client.query_points.return_value = MagicMock(points=[])

    result = await retrieve_sparse_chunks(sample_sparse_vector)

    assert result == []


# 11. Sparse vector conversion failure
@pytest.mark.asyncio
async def test_sparse_vector_conversion_failure(mock_qdrant_client):

    invalid_sparse_vector = MagicMock()
    invalid_sparse_vector.indices = None

    with pytest.raises(SparseRetrievalException) as exc_info:
        await retrieve_sparse_chunks(invalid_sparse_vector)

    assert exc_info.value.__cause__ is not None
    mock_qdrant_client.query_points.assert_not_awaited()


# 12. Qdrant retrieval failure
@pytest.mark.asyncio
async def test_qdrant_retrieval_failure(
    mock_qdrant_client,
    sample_sparse_vector
):
    mock_qdrant_client.query_points.side_effect = Exception(
        "Qdrant connection failed"
    )

    with pytest.raises(SparseRetrievalException) as exc_info:
        await retrieve_sparse_chunks(sample_sparse_vector)

    assert isinstance(exc_info.value.__cause__, Exception)
    mock_qdrant_client.query_points.assert_awaited_once()
