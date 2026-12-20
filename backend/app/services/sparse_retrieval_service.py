
from qdrant_client import models
from app.exceptions.myExceptions import SparseRetrievalException
from app.models.qdrant_model import client, COLLECTION_NAME, SPARSE_VECTOR_NAME, TOP_K
from fastembed import SparseEmbedding
import logging

logger = logging.getLogger(__name__)

def retrieve_sparse_chunks(
    sparse_vector: SparseEmbedding,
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
            query=models.SparseVector(
                indices=sparse_vector.indices.tolist(),
                values=sparse_vector.values.tolist(),
            ),
            using=SPARSE_VECTOR_NAME,
            query_filter=(
                models.Filter(must=must_conditions)
                if must_conditions else None
            ),
            limit=TOP_K,
            with_payload=True,
        )

        logger.info(
            "Sparse retrieval completed successfully. Retrieved %d chunks",
            len(results.points),
        )

        return results.points
    
    except Exception as exc:
        logger.exception("Sparse retrieval failed")

        raise SparseRetrievalException(
            500,"Unable to retrieve sparse chunks",
        ) from exc