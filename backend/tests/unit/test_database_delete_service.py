
import uuid
import pytest

from unittest.mock import MagicMock, AsyncMock

from fastapi import HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.services import database_delete_service
from app.services.database_delete_service import (
    get_document_by_id,
    delete_document_from_db
)
from app.database.models import Document
from app.exceptions.myExceptions import MetadataDeletionException


@pytest.fixture
def mock_db():
    db = MagicMock()
    db.execute = AsyncMock()
    db.commit = AsyncMock()
    db.rollback = AsyncMock()
    return db


@pytest.fixture
def document_id():
    return str(uuid.uuid4())


# =====================================================
# get_document_by_id() TESTS
# =====================================================

# 1. Successfully retrieve an existing document
@pytest.mark.asyncio
async def test_get_document_by_id_success(mock_db, document_id):

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = uuid.UUID(document_id)

    mock_db.execute.return_value = mock_result

    result = await get_document_by_id(mock_db, document_id)

    assert result == document_id
    mock_db.execute.assert_awaited_once()


# 2. Verify correct SQL query is executed
@pytest.mark.asyncio
async def test_get_document_by_id_executes_correct_query(
    mock_db,
    document_id
):
    expected_uuid = uuid.UUID(document_id)
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = uuid.UUID(document_id)

    mock_db.execute.return_value = mock_result

    result = await get_document_by_id(mock_db, document_id)

    mock_db.execute.assert_awaited_once()
    statement = mock_db.execute.call_args.args[0]

    assert statement.selected_columns.contains_column(Document.__table__.c.id)

    assert statement.whereclause is not None
    assert result == str(expected_uuid)


# 3. Document does not exist
@pytest.mark.asyncio
async def test_get_document_by_id_not_found(mock_db, document_id):

    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None

    mock_db.execute.return_value = mock_result

    with pytest.raises(HTTPException) as exc_info:
        await get_document_by_id(mock_db, document_id)

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Document not found"


# 4. Invalid UUID
@pytest.mark.asyncio
async def test_get_document_by_id_invalid_uuid(mock_db):

    with pytest.raises(ValueError):
        await get_document_by_id(mock_db, "invalid-uuid")

    mock_db.execute.assert_not_awaited()


# =====================================================
# delete_document_from_db() TESTS
# =====================================================

# 5. Successfully delete document metadata
@pytest.mark.asyncio
async def test_delete_document_from_db_success(mock_db, document_id):

    await delete_document_from_db(mock_db, document_id)

    mock_db.execute.assert_awaited_once()
    mock_db.commit.assert_awaited_once()
    mock_db.rollback.assert_not_awaited()


# 6. Verify correct delete statement
@pytest.mark.asyncio
async def test_delete_document_executes_correct_query(
    mock_db,
    document_id
):
    await delete_document_from_db(mock_db, document_id)

    statement = mock_db.execute.call_args.args[0]

    assert statement.table == Document.__table__


# 7. Verify commit happens after execute
@pytest.mark.asyncio
async def test_commit_after_execute(mock_db, document_id):

    await delete_document_from_db(mock_db, document_id)

    assert mock_db.method_calls[0][0] == "execute"
    assert mock_db.method_calls[1][0] == "commit"


# 8. Database execution failure
@pytest.mark.asyncio
async def test_delete_execution_failure(mock_db, document_id):

    mock_db.execute.side_effect = SQLAlchemyError("Database error")

    with pytest.raises(MetadataDeletionException) as exc_info:
        await delete_document_from_db(mock_db, document_id)

    assert isinstance(exc_info.value.__cause__, SQLAlchemyError)
    mock_db.rollback.assert_awaited_once()
    mock_db.commit.assert_not_awaited()


# 9. Database commit failure
@pytest.mark.asyncio
async def test_delete_commit_failure(mock_db, document_id):

    mock_db.commit.side_effect = SQLAlchemyError("Commit failed")

    with pytest.raises(MetadataDeletionException) as exc_info:
        await delete_document_from_db(mock_db, document_id)

    assert isinstance(exc_info.value.__cause__, SQLAlchemyError)
    mock_db.rollback.assert_awaited_once()


# 10. Invalid UUID during deletion
@pytest.mark.asyncio
async def test_delete_invalid_uuid(mock_db):

    with pytest.raises(ValueError):
        await delete_document_from_db(mock_db, "invalid-uuid")

    mock_db.execute.assert_not_awaited()
    mock_db.commit.assert_not_awaited()
    mock_db.rollback.assert_not_awaited()


# 11. Verify rollback is not called on successful deletion
@pytest.mark.asyncio
async def test_no_rollback_on_success(mock_db, document_id):

    await delete_document_from_db(mock_db, document_id)

    mock_db.rollback.assert_not_awaited()


# 12. Verify rollback happens exactly once on failure
@pytest.mark.asyncio
async def test_rollback_called_once_on_failure(mock_db, document_id):

    mock_db.execute.side_effect = SQLAlchemyError("Database error")

    with pytest.raises(MetadataDeletionException):
        await delete_document_from_db(mock_db, document_id)

    mock_db.rollback.assert_awaited_once()
