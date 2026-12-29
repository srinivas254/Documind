
import pytest
from unittest.mock import AsyncMock, MagicMock

from langchain_core.documents import Document

from app.services import dense_embeddings_service
from app.services.dense_embeddings_service import dense_embed_documents

from app.exceptions.myExceptions import DocumentEmbeddingsException


# --------------------------------------------------
# Helper function
# --------------------------------------------------

def mock_embeddings(monkeypatch, return_value=None, error=None):
    mock_model = MagicMock()

    mock_model.aembed_documents = AsyncMock(
        return_value=return_value
    )

    if error:
        mock_model.aembed_documents.side_effect = error

    monkeypatch.setattr(
        dense_embeddings_service,
        "embeddings_model",
        mock_model
    )

    return mock_model


# --------------------------------------------------
# 1. Single document embedding
# --------------------------------------------------

@pytest.mark.asyncio
async def test_single_document_embedding(monkeypatch):
    vectors = [[0.1, 0.2, 0.3]]

    mock_model = mock_embeddings(monkeypatch, vectors)

    chunks = [
        Document(page_content="Hello DocuMind")
    ]

    result = await dense_embed_documents(chunks)

    assert result == vectors
    mock_model.aembed_documents.assert_awaited_once_with(
        ["Hello DocuMind"]
    )


# --------------------------------------------------
# 2. Multiple document embeddings
# --------------------------------------------------

@pytest.mark.asyncio
async def test_multiple_document_embeddings(monkeypatch):
    vectors = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
        [0.7, 0.8, 0.9]
    ]

    mock_model = mock_embeddings(monkeypatch, vectors)

    chunks = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
        Document(page_content="Third document")
    ]

    result = await dense_embed_documents(chunks)

    assert result == vectors
    assert len(result) == 3

    mock_model.aembed_documents.assert_awaited_once_with(
        [
            "First document",
            "Second document",
            "Third document"
        ]
    )


# --------------------------------------------------
# 3. Empty input
# --------------------------------------------------

@pytest.mark.asyncio
async def test_empty_chunks(monkeypatch):
    mock_model = mock_embeddings(monkeypatch, [])

    result = await dense_embed_documents([])

    assert result == []

    mock_model.aembed_documents.assert_awaited_once_with([])


# --------------------------------------------------
# 4. Return type validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_returns_list_of_vectors(monkeypatch):
    vectors = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ]

    mock_embeddings(monkeypatch, vectors)

    chunks = [
        Document(page_content="First"),
        Document(page_content="Second")
    ]

    result = await dense_embed_documents(chunks)

    assert isinstance(result, list)

    for vector in result:
        assert isinstance(vector, list)


# --------------------------------------------------
# 5. Vector dimensions
# --------------------------------------------------

@pytest.mark.asyncio
async def test_embedding_dimensions_preserved(monkeypatch):
    vector = [0.1] * 768

    mock_embeddings(monkeypatch, [vector])

    chunks = [
        Document(page_content="Test document")
    ]

    result = await dense_embed_documents(chunks)

    assert len(result[0]) == 768


# --------------------------------------------------
# 6. Empty embedding response
# --------------------------------------------------

@pytest.mark.asyncio
async def test_empty_embedding_response(monkeypatch):
    mock_model = mock_embeddings(monkeypatch, [])

    chunks = [
        Document(page_content="Test document")
    ]

    result = await dense_embed_documents(chunks)

    assert result == []

    mock_model.aembed_documents.assert_awaited_once()


# --------------------------------------------------
# 7. Ollama failure handling
# --------------------------------------------------

@pytest.mark.asyncio
async def test_embedding_exception_handled(monkeypatch):
    original_exception = Exception("Ollama server unavailable")

    mock_embeddings(
        monkeypatch,
        error=original_exception
    )

    chunks = [
        Document(page_content="Test document")
    ]

    with pytest.raises(DocumentEmbeddingsException) as exc_info:
        await dense_embed_documents(chunks)

    assert exc_info.value.status_code == 500


# --------------------------------------------------
# 8. Exception chaining
# --------------------------------------------------

@pytest.mark.asyncio
async def test_original_exception_preserved(monkeypatch):
    original_exception = ConnectionError(
        "Unable to connect to Ollama"
    )

    mock_embeddings(
        monkeypatch,
        error=original_exception
    )

    chunks = [
        Document(page_content="Test document")
    ]

    with pytest.raises(DocumentEmbeddingsException) as exc_info:
        await dense_embed_documents(chunks)

    assert exc_info.value.__cause__ is original_exception


# --------------------------------------------------
# 9. Only page content passed to Ollama
# --------------------------------------------------

@pytest.mark.asyncio
async def test_only_page_content_is_embedded(monkeypatch):
    mock_model = mock_embeddings(
        monkeypatch,
        [[0.1, 0.2, 0.3]]
    )

    chunks = [
        Document(
            page_content="Document content",
            metadata={
                "source": "test.pdf",
                "document_id": "12345",
                "page": 1
            }
        )
    ]

    await dense_embed_documents(chunks)

    mock_model.aembed_documents.assert_awaited_once_with(
        ["Document content"]
    )


# --------------------------------------------------
# 10. Async invocation validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_embedding_function_is_awaited(monkeypatch):
    mock_model = mock_embeddings(
        monkeypatch,
        [[0.1, 0.2, 0.3]]
    )

    chunks = [
        Document(page_content="Test document")
    ]

    await dense_embed_documents(chunks)

    assert mock_model.aembed_documents.await_count == 1


# --------------------------------------------------
# 11. Embedding order preservation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_embedding_order_preserved(monkeypatch):
    vectors = [
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0]
    ]

    mock_model = mock_embeddings(monkeypatch, vectors)

    chunks = [
        Document(page_content="First"),
        Document(page_content="Second"),
        Document(page_content="Third")
    ]

    result = await dense_embed_documents(chunks)

    assert result == vectors

    passed_texts = (
        mock_model.aembed_documents.call_args.args[0]
    )

    assert passed_texts == ["First", "Second", "Third"]
