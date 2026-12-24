from fastapi import APIRouter, File, UploadFile, Depends, Response, status
from pathlib import Path
from tempfile import NamedTemporaryFile

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
)

from app.services.loaders_service import process_document
from app.services.splitters_service import split_documents
from app.services.dense_embeddings_service import dense_embed_documents
from app.services.sparse_embeddings_service import sparse_embed_documents
from app.services.qdrant_service import store_points
from app.services.dense_retrieval_service import retrieve_dense_chunks
from app.services.sparse_retrieval_service import retrieve_sparse_chunks
from langchain_core.documents import Document
from app.services.rrf_service import reciprocal_rank_fusion
from app.services.pgsql_service import store_document_metadata
from app.services.llm_service import llm_retrieval
from app.services.database_delete_service import get_document_by_id, delete_document_from_db
from app.services.delete_document_service import delete_document_points
from app.database.config import get_db
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.request_model import UploadDocumentRequest, UserQueryRequest
from app.models.response_model import UploadDocumentResponse, UserResponse

router = APIRouter()


@router.post("/upload", response_model=UploadDocumentResponse)
async def upload_document(
    request: UploadDocumentRequest = Depends(), db: AsyncSession = Depends(get_db)
):
    file = request.file
    documents, metadata = await process_document(file)
    chunks = split_documents(documents)
    dense_vectors = await dense_embed_documents(chunks)
    sparse_vectors = sparse_embed_documents(chunks)
    response, points_count = await store_points(chunks, dense_vectors, sparse_vectors)
    uploaded_file = await store_document_metadata(
        db=db,
        document_id=metadata["document_id"],
        filename=metadata["filename"],
        file_type=metadata["file_type"],
        file_size=metadata["file_size"],
        chunks_count=points_count,
    )

    await db.commit()

    return UploadDocumentResponse(
        message=response,
        id=str(uploaded_file.id),
        filename=uploaded_file.filename,
        file_type=uploaded_file.file_type,
        file_size=uploaded_file.file_size,
        chunks_count=uploaded_file.chunks_count,
        uploaded_at=uploaded_file.uploaded_at.isoformat(),
    )


@router.post("/retrieve", response_model=UserResponse)
async def retrieve_answer(request: UserQueryRequest):
    query = [request.query]
    query_document = Document(page_content=query[0])
    dense_vectors = await dense_embed_documents([query_document])
    sparse_vectors = sparse_embed_documents([query_document])
    dense_results = await retrieve_dense_chunks(
        dense_vector=dense_vectors[0],
        document_id=request.document_id,
    )
    sparse_results = await retrieve_sparse_chunks(
        sparse_vector=sparse_vectors[0],
        source=request.source,
        file_type=request.file_type,
    )
    content = reciprocal_rank_fusion(dense_results, sparse_results)
    context = "\n\n".join(content)
    response = await llm_retrieval(context, query[0])

    return UserResponse(answer=response)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_documents(document_id: str, db: AsyncSession = Depends(get_db)):
    document = await get_document_by_id(db, document_id)
    document_id = await delete_document_points(document)
    await delete_document_from_db(db, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)

