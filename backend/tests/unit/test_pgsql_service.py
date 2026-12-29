
import uuid
import pytest

from unittest.mock import MagicMock, AsyncMock
from sqlalchemy.exc import SQLAlchemyError

from app.services.pgsql_service import store_document_metadata
from app.database.models import Document
from app.exceptions.myExceptions import MetadataStorageException


@pytest.fixture
def mock_db():
    db = MagicMock()
    db.flush = AsyncMock()
    return db


@pytest.fixture
def document_data():
    return {
        "document_id": str(uuid.uuid4()),
        "filename": "test.pdf",
        "file_type": ".pdf",
        "file_size": 102400,
        "chunks_count": 10
    }


# 1. Successful metadata storage
@pytest.mark.asyncio
async def test_store_document_metadata_success(mock_db, document_data):

    result = await store_document_metadata(
        mock_db,
        **document_data
    )

    assert isinstance(result, Document)
    assert result.id == uuid.UUID(document_data["document_id"])
    assert result.filename == document_data["filename"]
    assert result.file_type == document_data["file_type"]
    assert result.file_size == document_data["file_size"]
    assert result.chunks_count == document_data["chunks_count"]


# 2. Document is added to the database session
@pytest.mark.asyncio
async def test_document_added_to_session(mock_db, document_data):

    result = await store_document_metadata(
        mock_db,
        **document_data
    )

    mock_db.add.assert_called_once_with(result)


# 3. Flush is awaited
@pytest.mark.asyncio
async def test_database_flush_is_called(mock_db, document_data):

    await store_document_metadata(
        mock_db,
        **document_data
    )

    mock_db.flush.assert_awaited_once()


# 4. Flush happens after adding the document
@pytest.mark.asyncio
async def test_document_added_before_flush(mock_db, document_data):

    await store_document_metadata(
        mock_db,
        **document_data
    )

    assert mock_db.method_calls[0][0] == "add"
    assert mock_db.method_calls[1][0] == "flush"


# 5. SQLAlchemy error during add
@pytest.mark.asyncio
async def test_add_database_error(mock_db, document_data):

    mock_db.add.side_effect = SQLAlchemyError("Database error")

    with pytest.raises(MetadataStorageException) as exc_info:
        await store_document_metadata(
            mock_db,
            **document_data
        )

    assert isinstance(exc_info.value.__cause__, SQLAlchemyError)
    mock_db.flush.assert_not_awaited()


# 6. SQLAlchemy error during flush
@pytest.mark.asyncio
async def test_flush_database_error(mock_db, document_data):

    mock_db.flush.side_effect = SQLAlchemyError("Flush failed")

    with pytest.raises(MetadataStorageException) as exc_info:
        await store_document_metadata(
            mock_db,
            **document_data
        )

    assert isinstance(exc_info.value.__cause__, SQLAlchemyError)
    mock_db.add.assert_called_once()
    mock_db.flush.assert_awaited_once()


# 7. Invalid UUID propagates as ValueError
@pytest.mark.asyncio
async def test_invalid_document_id(mock_db, document_data):

    document_data["document_id"] = "invalid-uuid"

    with pytest.raises(ValueError):
        await store_document_metadata(
            mock_db,
            **document_data
        )

    mock_db.add.assert_not_called()
    mock_db.flush.assert_not_awaited()


# 8. Verify returned document is the same object added to session
@pytest.mark.asyncio
async def test_returned_document_is_added_document(mock_db, document_data):

    result = await store_document_metadata(
        mock_db,
        **document_data
    )

    added_document = mock_db.add.call_args.args[0]

    assert result is added_document
