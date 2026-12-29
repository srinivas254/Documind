
import pytest

from unittest.mock import MagicMock, AsyncMock

from app.services import dense_retrieval_service
from app.services.dense_retrieval_service import retrieve_dense_chunks
from app.exceptions.myExceptions import DenseRetrievalException
from qdrant_client import models


@pytest.fixture
def mock_qdrant_client(monkeypatch):
    mock_client = MagicMock()
    mock_client.query_points = AsyncMock()

    monkeypatch.setattr(
        dense_retrieval_service,
        "client",
        mock_client
    )

    return mock_client


@pytest.fixture
def sample_dense_vector():
    return [0.1, 0.2, 0.3, 0.4]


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
async def test_retrieve_dense_chunks_success(
    mock_qdrant_client,
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    result = await retrieve_dense_chunks(sample_dense_vector)

    assert result == sample_results.points


# 2. Successful retrieval with document ID
@pytest.mark.asyncio
async def test_retrieve_dense_chunks_with_document_id(
    mock_qdrant_client,
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    document_id = "test-document-id"

    result = await retrieve_dense_chunks(
        sample_dense_vector,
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
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_dense_chunks(sample_dense_vector)

    query_filter = mock_qdrant_client.query_points.call_args.kwargs[
        "query_filter"
    ]

    assert query_filter is None


# 4. No filter when document ID is empty
@pytest.mark.asyncio
async def test_no_filter_when_document_id_is_empty(
    mock_qdrant_client,
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_dense_chunks(sample_dense_vector, "")

    query_filter = mock_qdrant_client.query_points.call_args.kwargs[
        "query_filter"
    ]

    assert query_filter is None


# 5. Verify collection name
@pytest.mark.asyncio
async def test_correct_collection_name(
    mock_qdrant_client,
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_dense_chunks(sample_dense_vector)

    assert (
        mock_qdrant_client.query_points.call_args.kwargs["collection_name"]
        == dense_retrieval_service.COLLECTION_NAME
    )


# 6. Verify dense vector configuration
@pytest.mark.asyncio
async def test_correct_dense_vector_configuration(
    mock_qdrant_client,
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_dense_chunks(sample_dense_vector)

    kwargs = mock_qdrant_client.query_points.call_args.kwargs

    assert kwargs["query"] == sample_dense_vector
    assert kwargs["using"] == dense_retrieval_service.DENSE_VECTOR_NAME


# 7. Verify retrieval limit and payload configuration
@pytest.mark.asyncio
async def test_correct_retrieval_configuration(
    mock_qdrant_client,
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_dense_chunks(sample_dense_vector)

    kwargs = mock_qdrant_client.query_points.call_args.kwargs

    assert kwargs["limit"] == dense_retrieval_service.TOP_K
    assert kwargs["with_payload"] is True


# 8. Verify Qdrant is called exactly once
@pytest.mark.asyncio
async def test_query_points_called_once(
    mock_qdrant_client,
    sample_dense_vector,
    sample_results
):
    mock_qdrant_client.query_points.return_value = sample_results

    await retrieve_dense_chunks(sample_dense_vector)

    mock_qdrant_client.query_points.assert_awaited_once()


# 9. Empty retrieval results
@pytest.mark.asyncio
async def test_empty_retrieval_results(
    mock_qdrant_client,
    sample_dense_vector
):
    mock_qdrant_client.query_points.return_value = MagicMock(points=[])

    result = await retrieve_dense_chunks(sample_dense_vector)

    assert result == []


# 10. Qdrant retrieval failure
@pytest.mark.asyncio
async def test_qdrant_retrieval_failure(
    mock_qdrant_client,
    sample_dense_vector
):
    mock_qdrant_client.query_points.side_effect = Exception(
        "Qdrant connection failed"
    )

    with pytest.raises(DenseRetrievalException) as exc_info:
        await retrieve_dense_chunks(sample_dense_vector)

    assert isinstance(exc_info.value.__cause__, Exception)
    mock_qdrant_client.query_points.assert_awaited_once()
