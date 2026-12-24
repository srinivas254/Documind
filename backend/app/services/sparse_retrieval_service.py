
from qdrant_client import models
from app.exceptions.myExceptions import SparseRetrievalException
from app.models.qdrant_model import client, COLLECTION_NAME, SPARSE_VECTOR_NAME, TOP_K
from fastembed import SparseEmbedding
import logging

logger = logging.getLogger(__name__)

async def retrieve_sparse_chunks(
    sparse_vector: SparseEmbedding,
    document_id: str | None = None,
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
            query=models.SparseVector(
                indices=sparse_vector.indices.tolist(),
                values=sparse_vector.values.tolist(),
            ),
            using=SPARSE_VECTOR_NAME,
            query_filter=query_filter,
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