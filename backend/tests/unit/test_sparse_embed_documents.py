
import pytest
from unittest.mock import MagicMock

from langchain_core.documents import Document
from fastembed import SparseEmbedding

from app.services import sparse_embeddings_service
from app.services.sparse_embeddings_service import sparse_embed_documents

from app.exceptions.myExceptions import DocumentEmbeddingsException


# --------------------------------------------------
# Helper function
# --------------------------------------------------

def mock_sparse_model(monkeypatch, vectors=None, error=None):
    mock_model = MagicMock()

    if error:
        mock_model.embed.side_effect = error
    else:
        mock_model.embed.return_value = iter(vectors or [])

    monkeypatch.setattr(
        sparse_embeddings_service,
        "sparse_model",
        mock_model
    )

    return mock_model


# --------------------------------------------------
# 1. Single document embedding
# --------------------------------------------------

def test_single_document_embedding(monkeypatch):
    vectors = [
        SparseEmbedding(
            indices=[1, 2, 3],
            values=[0.1, 0.2, 0.3]
        )
    ]

    mock_model = mock_sparse_model(monkeypatch, vectors)

    chunks = [
        Document(page_content="Hello DocuMind")
    ]

    result = sparse_embed_documents(chunks)

    assert result == vectors
    assert len(result) == 1

    mock_model.embed.assert_called_once_with(
        ["Hello DocuMind"]
    )


# --------------------------------------------------
# 2. Multiple document embeddings
# --------------------------------------------------

def test_multiple_document_embeddings(monkeypatch):
    vectors = [
        SparseEmbedding(indices=[1], values=[0.1]),
        SparseEmbedding(indices=[2], values=[0.2]),
        SparseEmbedding(indices=[3], values=[0.3])
    ]

    mock_model = mock_sparse_model(monkeypatch, vectors)

    chunks = [
        Document(page_content="First document"),
        Document(page_content="Second document"),
        Document(page_content="Third document")
    ]

    result = sparse_embed_documents(chunks)

    assert len(result) == 3
    assert result == vectors

    mock_model.embed.assert_called_once_with(
        [
            "First document",
            "Second document",
            "Third document"
        ]
    )


# --------------------------------------------------
# 3. Empty input
# --------------------------------------------------

def test_empty_chunks(monkeypatch):
    mock_model = mock_sparse_model(monkeypatch)

    result = sparse_embed_documents([])

    assert result == []

    mock_model.embed.assert_called_once_with([])


# --------------------------------------------------
# 4. Return type validation
# --------------------------------------------------

def test_returns_list_of_sparse_embeddings(monkeypatch):
    vectors = [
        SparseEmbedding(indices=[1, 2], values=[0.1, 0.2])
    ]

    mock_sparse_model(monkeypatch, vectors)

    chunks = [
        Document(page_content="Test document")
    ]

    result = sparse_embed_documents(chunks)

    assert isinstance(result, list)

    for vector in result:
        assert isinstance(vector, SparseEmbedding)


# --------------------------------------------------
# 5. Only page content is passed to model
# --------------------------------------------------

def test_only_page_content_is_embedded(monkeypatch):
    mock_model = mock_sparse_model(
        monkeypatch,
        [
            SparseEmbedding(indices=[1], values=[0.1])
        ]
    )

    chunks = [
        Document(
            page_content="Document content",
            metadata={
                "source": "test.pdf",
                "document_id": "12345"
            }
        )
    ]

    sparse_embed_documents(chunks)

    mock_model.embed.assert_called_once_with(
        ["Document content"]
    )


# --------------------------------------------------
# 6. Embedding order preservation
# --------------------------------------------------

def test_embedding_order_preserved(monkeypatch):
    vectors = [
        SparseEmbedding(indices=[1], values=[0.1]),
        SparseEmbedding(indices=[2], values=[0.2]),
        SparseEmbedding(indices=[3], values=[0.3])
    ]

    mock_model = mock_sparse_model(monkeypatch, vectors)

    chunks = [
        Document(page_content="First"),
        Document(page_content="Second"),
        Document(page_content="Third")
    ]

    result = sparse_embed_documents(chunks)

    assert result == vectors

    passed_texts = mock_model.embed.call_args.args[0]

    assert passed_texts == ["First", "Second", "Third"]


# --------------------------------------------------
# 7. Sparse model failure handling
# --------------------------------------------------

def test_sparse_embedding_exception_handled(monkeypatch):
    original_exception = Exception("FastEmbed failed")

    mock_sparse_model(
        monkeypatch,
        error=original_exception
    )

    chunks = [
        Document(page_content="Test document")
    ]

    with pytest.raises(DocumentEmbeddingsException) as exc_info:
        sparse_embed_documents(chunks)

    assert exc_info.value.status_code == 500


# --------------------------------------------------
# 8. Exception chaining
# --------------------------------------------------

def test_original_exception_preserved(monkeypatch):
    original_exception = RuntimeError(
        "Sparse model unavailable"
    )

    mock_sparse_model(
        monkeypatch,
        error=original_exception
    )

    chunks = [
        Document(page_content="Test document")
    ]

    with pytest.raises(DocumentEmbeddingsException) as exc_info:
        sparse_embed_documents(chunks)

    assert exc_info.value.__cause__ is original_exception


# --------------------------------------------------
# 9. Empty model response
# --------------------------------------------------

def test_empty_embedding_response(monkeypatch):
    mock_model = mock_sparse_model(monkeypatch, [])

    chunks = [
        Document(page_content="Test document")
    ]

    result = sparse_embed_documents(chunks)

    assert result == []


# --------------------------------------------------
# 10. Model invoked exactly once
# --------------------------------------------------

def test_sparse_model_called_once(monkeypatch):
    mock_model = mock_sparse_model(
        monkeypatch,
        [
            SparseEmbedding(indices=[1], values=[0.1])
        ]
    )

    chunks = [
        Document(page_content="Test document")
    ]

    sparse_embed_documents(chunks)

    mock_model.embed.assert_called_once()
