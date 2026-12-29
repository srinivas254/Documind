
from unittest.mock import AsyncMock
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import text
from qdrant_client import models

from app.routers import primary
from app.services import qdrant_service
from app.models.qdrant_model import (
    client as qdrant_test_client,
    TEST_COLLECTION_NAME,
)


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
async def test_upload_document(
    client,
    test_session_factory,
    monkeypatch,
):
    # Mock expensive embedding generation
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

    # Redirect actual Qdrant storage to test collection
    monkeypatch.setattr(
        qdrant_service,
        "COLLECTION_NAME",
        TEST_COLLECTION_NAME,
    )

    file_content = (
        b"DocuMind integration testing. "
        b"This document tests file processing, "
        b"chunking, embeddings and database storage."
    )

    response = await client.post(
        "/upload",
        files={
            "file": (
                "integration_test.txt",
                file_content,
                "text/plain",
            )
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "integration_test.txt"
    assert data["file_type"] == "txt"
    assert data["file_size"] == len(file_content)
    assert data["chunks_count"] > 0
    assert data["id"]
    assert data["uploaded_at"]

    document_id = data["id"]

    # Verify PostgreSQL metadata
    async with test_session_factory() as db:
        result = await db.execute(
            text("""
                SELECT filename, file_type, file_size, chunks_count
                FROM files_metadata
                WHERE id = CAST(:document_id AS UUID)
            """),
            {"document_id": document_id},
        )

        record = result.fetchone()

    assert record is not None
    assert record.filename == "integration_test.txt"
    assert record.file_type == "txt"
    assert record.file_size == len(file_content)
    assert record.chunks_count == data["chunks_count"]

    # Verify Qdrant points
    qdrant_result = await qdrant_test_client.count(
        collection_name=TEST_COLLECTION_NAME,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        ),
        exact=True,
    )

    assert qdrant_result.count == data["chunks_count"]
