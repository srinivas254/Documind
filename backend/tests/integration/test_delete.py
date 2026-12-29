
from uuid import uuid4

import numpy as np
import pytest
from types import SimpleNamespace
from sqlalchemy import text
from qdrant_client import models
from langchain_core.documents import Document

from app.services import qdrant_service
from app.services import delete_document_service
from app.services.pgsql_service import store_document_metadata
from app.models.qdrant_model import (
    client as qdrant_test_client,
    TEST_COLLECTION_NAME,
)


@pytest.mark.asyncio
async def test_delete_document(
    client,
    test_session_factory,
    monkeypatch,
):
    document_id = str(uuid4())

    # Redirect Qdrant operations to test collection
    monkeypatch.setattr(
        qdrant_service,
        "COLLECTION_NAME",
        TEST_COLLECTION_NAME,
    )

    monkeypatch.setattr(
        delete_document_service,
        "COLLECTION_NAME",
        TEST_COLLECTION_NAME,
    )

    # Create actual PostgreSQL metadata
    async with test_session_factory() as db:
        await store_document_metadata(
            db=db,
            document_id=document_id,
            filename="delete_test.txt",
            file_type="txt",
            file_size=100,
            chunks_count=1,
        )

        await db.commit()

    # Insert an actual Qdrant point
    document = Document(
        page_content="Document created for deletion testing.",
        metadata={"document_id": document_id},
    )

    sparse_vector = SimpleNamespace(
        indices=np.array([1, 2, 3]),
        values=np.array([0.5, 0.3, 0.2]),
    )

    await qdrant_service.store_points(
        chunks=[document],
        dense_vectors=[[0.1] * 768],
        sparse_vectors=[sparse_vector],
    )

    # Verify that the point exists before deletion
    before_delete = await qdrant_test_client.count(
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

    assert before_delete.count == 1

    # Call actual DELETE API
    response = await client.delete(
        f"/documents/{document_id}"
    )

    assert response.status_code == 204

    # Verify PostgreSQL record was deleted
    async with test_session_factory() as db:
        result = await db.execute(
            text("""
                SELECT id
                FROM files_metadata
                WHERE id = CAST(:document_id AS UUID)
            """),
            {"document_id": document_id},
        )

        record = result.fetchone()

    assert record is None

    # Verify Qdrant point was deleted
    after_delete = await qdrant_test_client.count(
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

    assert after_delete.count == 0
