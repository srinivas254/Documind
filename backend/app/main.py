from fastapi import FastAPI 
from fastapi.middleware.cors import CORSMiddleware
from app.routers.primary import router as primary_router
from app.exceptions.myExceptions import (
    InvalidUploadException,
    DocumentSplittingException,
    DocumentEmbeddingsException,
    DocumentProcessingException,
    VectorProcessingException,
    DenseRetrievalException,
    SparseRetrievalException,
    MetadataStorageException,
    LLMGenerationException,
    QdrantDeletionException,
    MetadataDeletionException
)
from app.exceptions.exception_handlers import (
    invalid_upload_exception_handler,
    document_splitting_exception_handler,
    document_embedding_exception_handler,
    document_processing_exception_handler,
    vector_processing_exception_handler,
    dense_retrieval_exception_handler,
    sparse_retrieval_exception_handler,
    metadata_storage_exception_handler,
    llm_generation_exception_handler,
    qdrant_deletion_exception_handler,
    metadata_deletion_exception_handler
)

import app.utils.logging_config

from app.database.config import Base, engine
from app.database.models import Document
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield

app = FastAPI(lifespan=lifespan)

origins = [
    "http://localhost:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(primary_router)

app.add_exception_handler(
    InvalidUploadException,
    invalid_upload_exception_handler
    )

app.add_exception_handler(
    DocumentSplittingException,
    document_splitting_exception_handler
)

app.add_exception_handler(
    DocumentEmbeddingsException,
    document_embedding_exception_handler
)

app.add_exception_handler(
    DocumentProcessingException,
    document_processing_exception_handler
)

app.add_exception_handler(
    VectorProcessingException,
    vector_processing_exception_handler
)

app.add_exception_handler(
    DenseRetrievalException,
    dense_retrieval_exception_handler
)

app.add_exception_handler(
    SparseRetrievalException,
    sparse_retrieval_exception_handler
)

app.add_exception_handler(
    LLMGenerationException,
    llm_generation_exception_handler
)

app.add_exception_handler(
    MetadataStorageException,
    metadata_storage_exception_handler
)

app.add_exception_handler(
    QdrantDeletionException,
    qdrant_deletion_exception_handler
)

app.add_exception_handler(
    MetadataDeletionException,
    metadata_deletion_exception_handler
)
