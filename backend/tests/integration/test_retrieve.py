
from unittest.mock import AsyncMock
from types import SimpleNamespace

import numpy as np
import pytest
from langchain_core.documents import Document

from app.routers import primary
from app.services import qdrant_service
from app.services import dense_retrieval_service
from app.services import sparse_retrieval_service
from app.models.qdrant_model import TEST_COLLECTION_NAME


def fake_dense_embeddings(documents):
    return [[0.1] * 768 for _ in documents]


def fake_sparse_embeddings(documents):
    return [
        SimpleNamespace(
            indices=np.array([1, 2, 3]),
            values=np.array([0.5, 0.3, 0.2]),
        )
        for _ in documents
    ]


@pytest.mark.asyncio
async def test_retrieve_answer(
    client,
    monkeypatch,
):
    document_id = "integration-retrieve-test"

    # Use the test collection for storage and retrieval
    monkeypatch.setattr(
        qdrant_service,
        "COLLECTION_NAME",
        TEST_COLLECTION_NAME,
    )

    monkeypatch.setattr(
        dense_retrieval_service,
        "COLLECTION_NAME",
        TEST_COLLECTION_NAME,
    )

    monkeypatch.setattr(
        sparse_retrieval_service,
        "COLLECTION_NAME",
        TEST_COLLECTION_NAME,
    )

    # Seed a real document in Qdrant
    document = Document(
        page_content="DocuMind stores and retrieves document chunks.",
        metadata={"document_id": document_id},
    )

    await qdrant_service.store_points(
        chunks=[document],
        dense_vectors=[[0.1] * 768],
        sparse_vectors=fake_sparse_embeddings([document]),
    )

    # Mock expensive external calls
    monkeypatch.setattr(
        primary,
        "dense_embed_documents",
        AsyncMock(side_effect=fake_dense_embeddings),
    )

    monkeypatch.setattr(
        primary,
        "sparse_embed_documents",
        fake_sparse_embeddings,
    )

    llm_mock = AsyncMock(return_value="This is the retrieved test answer.")

    monkeypatch.setattr(
        primary,
        "llm_retrieval",
        llm_mock,
    )

    response = await client.post(
        "/retrieve",
        json={
            "query": "What does DocuMind do?",
            "document_id": document_id,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "This is the retrieved test answer."

    # Verify that the LLM received retrieved context
    llm_mock.assert_awaited_once()

    context = llm_mock.await_args.args[0]

    assert "DocuMind stores and retrieves document chunks." in context
