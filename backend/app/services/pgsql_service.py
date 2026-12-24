from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.exc import SQLAlchemyError
from app.database.models import Document
import uuid
from app.exceptions.myExceptions import (
    MetadataStorageException
)
import logging

logger = logging.getLogger(__name__)

async def store_document_metadata(
    db: AsyncSession,
    document_id: str,
    filename: str,
    file_type: str,
    file_size: int,
    chunks_count: int
    ) -> Document:

    try:
        document = Document(
            id=uuid.UUID(document_id),
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            chunks_count=chunks_count
        )

        db.add(document)
        await db.flush()

        logger.info(
            "Document metadata inserted: %s | UUID: %s",
            filename,
            document.id
        )
        return document

    except SQLAlchemyError as exc:
        logger.exception(
            "Metadata storage failed due to database error: %s",
            filename
        )

        raise MetadataStorageException(
            500,"Failed to store document metadata due to a database issue"
        ) from exc