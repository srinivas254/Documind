from qdrant_client import models
from app.exceptions.myExceptions import DenseRetrievalException
from app.models.qdrant_model import client, COLLECTION_NAME, DENSE_VECTOR_NAME, TOP_K
import logging

logger = logging.getLogger(__name__)

def retrieve_dense_chunks(
    dense_vector: list[float],
    source: str | None = None,
    file_type: str | None = None,
) -> list:

    must_conditions = []

    if source:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.source",
                match=models.MatchValue(value=source),
            )
        )
    
    if file_type:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.filetype",
                match=models.MatchValue(value=file_type),
            )
        )

    try:
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=dense_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=(
                models.Filter(must=must_conditions)
                if must_conditions else None
                ),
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