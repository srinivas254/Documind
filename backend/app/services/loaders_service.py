from fastapi import UploadFile
from pathlib import Path
from tempfile import NamedTemporaryFile
import uuid
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader,
)
from app.exceptions.myExceptions import (
    InvalidUploadException
)

import logging

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".md"}


async def process_document(file: UploadFile) -> tuple[list[dict], dict]:
    #validate filename and extension
    if not file.filename:
        logger.warning("Document upload rejected: filename is missing")
        raise InvalidUploadException(400, "Filename is required")

    extension = Path(file.filename).suffix.lower()

    document_id = str(uuid.uuid4())

    if extension not in SUPPORTED_EXTENSIONS:
        logger.warning(
            "Document upload rejected: unsupported extension: %s", extension)
        raise InvalidUploadException(400, "Unsupported file type")

    MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
    CHUNK_SIZE = 4 * 1024 * 1024      # 4 MB

    temp_path = None

    logger.info("Document upload started: %s", file.filename)
    
    try:
        total_size = 0

        # Create temporary file and write uploaded content in chunks
        try:
            with NamedTemporaryFile(
                suffix=extension,
                delete=False,
            ) as temp_file:

                temp_path = Path(temp_file.name)

                # Read uploaded file in chunks
                while True:
                    try:
                        chunk = await file.read(CHUNK_SIZE)
                    except OSError as exc:
                        logger.exception(
                            "Failed to read uploaded file: %s",
                            file.filename
                        )
                        raise InvalidUploadException(
                            500, "Unable to read uploaded file"
                        ) from exc

                    if not chunk:
                        break

                    total_size += len(chunk)

                    if total_size > MAX_FILE_SIZE:
                        logger.warning(
                            "Document upload rejected: size limit exceeded: %s",
                            file.filename
                        )
                        raise InvalidUploadException(
                            413,"File size exceeded. Please upload a file below 20 MB."
                    )

                    # Write chunk directly to temporary file
                    temp_file.write(chunk)

        except OSError as exc:
            logger.exception(
                "Failed to create or write temporary file for: %s",
                file.filename
            )
            raise InvalidUploadException(
                500, "Unable to create or write temporary file"
            ) from exc

        # Check whether the uploaded file is empty
        if total_size == 0:
            logger.warning(
                "Document upload rejected: empty file: %s",
                file.filename
            )
            raise InvalidUploadException(
                400, "Uploaded file is empty"
            )

        # Select the appropriate LangChain loader
        if extension == ".pdf":
            loader = PyPDFLoader(str(temp_path))

        elif extension == ".docx":
            loader = Docx2txtLoader(str(temp_path))

        elif extension == ".csv":
            loader = CSVLoader(str(temp_path))

        else:
            # TXT and Markdown
            loader = TextLoader(str(temp_path),encoding="utf-8")

        # Extract document content
        try:
            documents = loader.load()

        except Exception as exc:
            logger.exception(
                "Document processing failed: %s",
                file.filename
            )
            raise InvalidUploadException(
                422, "Unable to process uploaded document"
            ) from exc

        if not documents:
            logger.warning(
                "No content could be extracted from: %s",
                file.filename
            )
            raise InvalidUploadException(
                422, "No content could be extracted"
            )

         #  Return extracted text and metadata
        result = [
            {
                "page_content": doc.page_content,
                "metadata": {
                    **doc.metadata,
                    "document_id":document_id,
                    "source": file.filename,
                    "filetype": file.filename.split(".")[-1].lower(),
                },
            }
            for doc in documents
        ]

        logger.info(
            "Document processed successfully: %s | Size: %d bytes | Chunks: %d",
            file.filename,
            total_size,
            len(result)
        )

        metadata = {
            "document_id":document_id,
            "filename":file.filename,
            "file_type":extension.lstrip("."),
            "file_size":total_size,
        }

        return result, metadata

    finally:
        # Delete the temporary file
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.exception(
                    "Failed to delete temporary file: %s",
                    temp_path
                )

        # Close the uploaded file
        await file.close() 