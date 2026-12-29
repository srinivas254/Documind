from app.models.qdrant_model import client,COLLECTION_NAME, DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from qdrant_client import models
from langchain_core.documents import Document
from fastembed import SparseEmbedding
from uuid import uuid4
from app.exceptions.myExceptions import (
    DocumentProcessingException,
    VectorProcessingException
)

import logging

logger = logging.getLogger(__name__)

async def store_points(
    chunks: list[Document], 
    dense_vectors: list[list[float]],
    sparse_vectors: list[SparseEmbedding]
    ) -> tuple[str, int]: 

    if not (
        len(chunks) == len(dense_vectors) == len(sparse_vectors)
    ):
        raise DocumentProcessingException(
            500, "Mismatch in document and embedding counts"
        )

    logger.info(
        "Starting Qdrant point construction | Documents: %d",
        len(chunks)
    )

    points = []

    try:
        for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors):
            point = models.PointStruct(
                id=str(uuid4()),
                vector={
                    DENSE_VECTOR_NAME:dense,
                    SPARSE_VECTOR_NAME:models.SparseVector(
                        indices=sparse.indices.tolist(),
                        values=sparse.values.tolist(),
                    ),
                },
                payload={
                    "text": chunk.page_content,
                    "metadata": chunk.metadata,
                },
            )

            points.append(point)

        if len(points) != len(chunks):
            logger.warning(
                "Point construction count mismatch | Expected: %d | Generated: %d",
                len(chunks),
                len(points)
            )

            raise VectorProcessingException(
                500, "Point construction count mismatch"
            )

        logger.info(
            "Qdrant point construction completed successfully | Points: %d",
            len(points)
        )

    except Exception as exc:
        logger.exception("Failed to construct Qdrant points")

        raise VectorProcessingException(
            500, "Failed to construct vector storage points"
        ) from exc

    logger.info(
        "Starting Qdrant upsert | Points: %d",
        len(points)
    )

    try:
        await client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            timeout=120,
        )

        logger.info(
            "Qdrant upsert completed successfully | Points: %d",
            len(points)
        )
    except Exception as exc:
        logger.exception("Failed to save documents to Qdrant")

        raise VectorProcessingException(
            500, "Failed to save documents to vector database"
        ) from exc


    return f"Inserted {len(points)} points successfully", len(points)
