import uuid
from fastapi import HTTPException
from sqlalchemy import select, delete
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from app.database.models import Document
from app.exceptions.myExceptions import MetadataDeletionException
import logging

logger = logging.getLogger(__name__)


async def get_document_by_id(db: AsyncSession, document_id: str) -> str:
    document_uuid = uuid.UUID(document_id)
    statement = select(Document.id).where(Document.id == document_uuid)
    result = await db.execute(statement)
    document_id = result.scalar_one_or_none()

    if document_id is None:
        logger.warning("Document not found in database. UUID: %s", document_uuid)
        raise HTTPException(status_code=404, detail="Document not found")

    logger.info("Document retrieved successfully. UUID: %s", document_id)

    return str(document_id)


async def delete_document_from_db(db: AsyncSession, document_id: str) -> None:
    try:
        document_uuid = uuid.UUID(document_id)
        statement = delete(Document).where(Document.id == document_uuid)
        await db.execute(statement)
        await db.commit()

        logger.info("Document metadata deleted successfully. UUID: %s", document_uuid)
    except SQLAlchemyError as exc:
        await db.rollback()

        logger.exception("Failed to delete document metadata. UUID: %s", document_id)

        raise MetadataDeletionException(
            500, "Failed to delete document metadata due to a database issue"
        ) from exc
