from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.exceptions.myExceptions import (
    DocumentSplittingException
)
import logging

logger = logging.getLogger(__name__)

def split_documents(documents: list[dict]) -> list[Document]:

    # Convert dictionaries into LangChain Document objects
    langchain_documents = [
        Document(
            page_content=doc["page_content"],
            metadata=doc["metadata"]
        )
        for doc in documents
    ]

    # Create the splitter object
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=[
            "\n\n",  
            "\n",    
            ". ",    
            "? ",   
            "! ",   
            "; ",    
            ", ",    
            " ",
        ],
        length_function=len,
        is_separator_regex=False
    )

    logger.info(
        "Starting document splitting | Documents: %d | Chunk size: 1000 | Overlap: 150",
        len(langchain_documents)
    )

     # Split the documents
    try:
        chunks = splitter.split_documents(langchain_documents)

    except Exception as exc:
        logger.exception("Failed to split documents into chunks")
        raise DocumentSplittingException(
            500, "Unable to split document into chunks"
        ) from exc

    # Remove empty or whitespace-only chunks
    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:
        logger.warning("Document splitting produced no valid content chunks")
        raise DocumentSplittingException(
            422,"No valid content chunks generated from document"
        )

    logger.info(
        "Document splitting completed successfully | Generated chunks: %d",
        len(chunks)
    )

    return chunks