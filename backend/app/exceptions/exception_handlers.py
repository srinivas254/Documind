from fastapi import Request
from fastapi.responses import JSONResponse

from app.exceptions.myExceptions import (
    InvalidUploadException,
    DocumentSplittingException,
    DocumentEmbeddingsException,
    DocumentProcessingException,
    VectorProcessingException,
    DenseRetrievalException,
    SparseRetrievalException,
    LLMGenerationException,
    MetadataStorageException,
    QdrantDeletionException,
    MetadataDeletionException
)

async def invalid_upload_exception_handler(
    request: Request,
    exc: InvalidUploadException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail
        }
    )

async def document_splitting_exception_handler(
    request: Request,
    exc: DocumentSplittingException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def document_embedding_exception_handler(
    request: Request,
    exc: DocumentEmbeddingsException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def document_processing_exception_handler(
    request: Request,
    exc: DocumentProcessingException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def vector_processing_exception_handler(
    request: Request,
    exc: VectorProcessingException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def dense_retrieval_exception_handler(
    request: Request,
    exc: DenseRetrievalException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def sparse_retrieval_exception_handler(
    request: Request,
    exc: SparseRetrievalException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def metadata_storage_exception_handler(
    request: Request,
    exc: MetadataStorageException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def llm_generation_exception_handler(
    request: Request,
    exc: LLMGenerationException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def qdrant_deletion_exception_handler(
    request: Request,
    exc: QdrantDeletionException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )

async def metadata_deletion_exception_handler(
    request: Request,
    exc: MetadataDeletionException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message
        }
    )