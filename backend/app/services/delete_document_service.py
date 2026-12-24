import logging
from qdrant_client import models
from app.models.qdrant_model import client, COLLECTION_NAME
from app.exceptions.myExceptions import (
    QdrantDeletionException
)

logger = logging.getLogger(__name__)

async def delete_document_points(document_id: str) -> str:

    try:
        await client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

        logger.info("Qdrant points deleted for document_id: %s", document_id)

        return document_id
    
    except Exception as exc:
        logger.exception("Qdrant deletion failed for document_id: %s", document_id)
        raise QdrantDeletionException(
            500, "Failed to delete document points from Qdrant"
        ) from exc
    