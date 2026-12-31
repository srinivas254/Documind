from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from app.exceptions.myExceptions import DocumentEmbeddingsException
from app.models.qdrant_model import ollama_base_url

import logging

logger = logging.getLogger(__name__)


embeddings_model = OllamaEmbeddings(model="nomic-embed-text", base_url=ollama_base_url)


async def dense_embed_documents(chunks: list[Document]) -> list[list[float]]:
    texts = [chunk.page_content for chunk in chunks]

    logger.info("Starting dense embedding generation | Documents: %d", len(texts))

    logger.info("Ollama base URL: %s", ollama_base_url)
    logger.info("Ollama client: %s", embeddings_model)

    try:
        vectors = await embeddings_model.aembed_documents(texts)

        logger.info(
            "Dense embedding generation completed successfully | Embeddings: %d | Dimensions: %d",
            len(vectors),
            len(vectors[0]) if vectors else 0,
        )

        return vectors

    except Exception as exc:
        logger.exception("Failed to generate dense document embeddings")

        raise DocumentEmbeddingsException(
            500, "Failed to generate dense document embeddings"
        ) from exc
