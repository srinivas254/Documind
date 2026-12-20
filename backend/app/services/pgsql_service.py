from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError
from app.database.models import Document
from app.exceptions.myExceptions import (
    MetadataStorageException
)
import logging

logger = logging.getLogger(__name__)

def store_document_metadata(
    db: Session,
    filename: str,
    file_type: str,
    file_size: int,
    chunks_count: int
    ) -> None:

    try:
        document = Document(
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            chunks_count=chunks_count
        )

        db.add(document)
        db.flush()

        logger.info(
            "Document metadata inserted: %s | UUID: %s",
            filename,
            document.id
        )

    except SQLAlchemyError as exc:
        logger.exception(
            "Metadata storage failed due to database error: %s",
            filename
        )

        raise MetadataStorageException(
            500,"Failed to store document metadata due to a database issue"
        ) from exc