from app.models.qdrant_model import client,COLLECTION_NAME
from fastembed import SparseTextEmbedding, SparseEmbedding
from langchain_core.documents import Document
from app.exceptions.myExceptions import DocumentEmbeddingsException

import logging 

logger = logging.getLogger(__name__)

sparse_model = SparseTextEmbedding(
    model_name="Qdrant/bm25"
)

def sparse_embed_documents(chunks: list[Document]) -> list[SparseEmbedding]:
    texts = [chunk.page_content for chunk in chunks]

    logger.info(
        "Starting sparse embedding generation | Documents: %d",
        len(texts)
    )

    try:
        sparse_vectors = list(sparse_model.embed(texts))

        logger.info(
            "Sparse embedding generation completed successfully | Embeddings: %d",
            len(sparse_vectors)
        )

        return sparse_vectors
    
    except Exception as exc:
        logger.exception("Failed to generate sparse document embeddings")

        raise DocumentEmbeddingsException(
            500, "Failed to generate sparse document embeddings"
        ) from exc