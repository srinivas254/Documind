from qdrant_client import models
from app.exceptions.myExceptions import DenseRetrievalException
from app.models.qdrant_model import client, COLLECTION_NAME, DENSE_VECTOR_NAME, TOP_K
import logging

logger = logging.getLogger(__name__)

async def retrieve_dense_chunks(
    dense_vector: list[float],
    document_id: str | None = None
) -> list:

    query_filter = None

    if document_id:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.document_id",
                    match=models.MatchValue(value=document_id),
                )
            ]
        )

    try:
        results = await client.query_points(
            collection_name=COLLECTION_NAME,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=query_filter,
            limit=TOP_K,
            with_payload=True,
        )

        logger.info(
            "Dense retrieval completed successfully. Retrieved %d chunks",
            len(results.points),
        )

        return results.points

    except Exception as exc:
        logger.exception("Dense retrieval failed")

        raise DenseRetrievalException(
            500,"Unable to retrieve dense chunks",
        ) from exc