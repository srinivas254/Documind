
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import UploadFile
from app.services.loaders_service import process_document
from app.services import loaders_service

from app.exceptions.myExceptions import InvalidUploadException


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def create_upload_file(filename="test.txt", content=b"Hello DocuMind"):
    return UploadFile(
        filename=filename,
        file=io.BytesIO(content)
    )


def create_documents():
    return [
        SimpleNamespace(
            page_content="First page content",
            metadata={"page": 1}
        ),
        SimpleNamespace(
            page_content="Second page content",
            metadata={"page": 2}
        )
    ]


def mock_loader(monkeypatch, loader_name, documents=None, error=None):
    loader = MagicMock()

    if error:
        loader.load.side_effect = error
    else:
        loader.load.return_value = (
            documents if documents is not None else create_documents()
        )

    constructor = MagicMock(return_value=loader)
    monkeypatch.setattr(loaders_service, loader_name, constructor)

    return constructor, loader


# --------------------------------------------------
# 1. Filename and extension validation
# --------------------------------------------------

@pytest.mark.parametrize("filename", [None, ""])
@pytest.mark.asyncio
async def test_missing_filename(filename):
    file = create_upload_file(filename=filename)

    with pytest.raises(InvalidUploadException):
        await process_document(file)


@pytest.mark.parametrize(
    "filename",
    [
        "test.exe",
        "test.jpg",
        "test.json",
        "test.py",
        "test.pdf.exe",
        "test"
    ]
)
@pytest.mark.asyncio
async def test_unsupported_file_extension(filename):
    file = create_upload_file(filename=filename)

    with pytest.raises(InvalidUploadException):
        await process_document(file)


# --------------------------------------------------
# 2. Supported extensions and loader selection
# --------------------------------------------------

@pytest.mark.parametrize(
    "filename, loader_name",
    [
        ("test.pdf", "PyPDFLoader"),
        ("test.docx", "Docx2txtLoader"),
        ("test.csv", "CSVLoader"),
        ("test.txt", "TextLoader"),
        ("test.md", "TextLoader"),
    ]
)
@pytest.mark.asyncio
async def test_correct_loader_selected(
    filename, loader_name, monkeypatch
):
    constructor, loader = mock_loader(
        monkeypatch,
        loader_name
    )

    file = create_upload_file(filename=filename)

    result, metadata = await process_document(file)

    constructor.assert_called_once()

    if loader_name == "TextLoader":
        assert constructor.call_args.kwargs["encoding"] == "utf-8"

    assert len(result) == 2


@pytest.mark.asyncio
async def test_uppercase_extension_supported(monkeypatch):
    constructor, loader = mock_loader(
        monkeypatch,
        "PyPDFLoader"
    )

    file = create_upload_file(filename="TEST.PDF")

    result, metadata = await process_document(file)

    constructor.assert_called_once()
    assert metadata["file_type"] == "pdf"


# --------------------------------------------------
# 3. File size validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_empty_file():
    file = create_upload_file(content=b"")

    with pytest.raises(InvalidUploadException):
        await process_document(file)

    assert file.file.closed


@pytest.mark.asyncio
async def test_file_exceeding_maximum_size():
    # 20 MB + 1 byte
    content = b"a" * (20 * 1024 * 1024 + 1)

    file = create_upload_file(content=content)

    with pytest.raises(InvalidUploadException):
        await process_document(file)

    assert file.file.closed


@pytest.mark.asyncio
async def test_file_exactly_20mb(monkeypatch):
    mock_loader(monkeypatch, "TextLoader")

    content = b"a" * (20 * 1024 * 1024)
    file = create_upload_file(content=content)

    result, metadata = await process_document(file)

    assert metadata["file_size"] == 20 * 1024 * 1024
    assert len(result) == 2
    assert file.file.closed


@pytest.mark.asyncio
async def test_file_read_in_multiple_chunks(monkeypatch):
    constructor, loader = mock_loader(monkeypatch, "TextLoader")

    content = b"a" * (5 * 1024 * 1024)

    file = create_upload_file(content=content)

    read = AsyncMock(wraps=file.read)
    file.read = read

    result, metadata = await process_document(file)

    # 5 MB requires two non-empty reads and one final empty read.
    assert read.await_count == 3
    assert metadata["file_size"] == len(content)


# --------------------------------------------------
# 4. File reading failures
# --------------------------------------------------

@pytest.mark.asyncio
async def test_file_read_oserror():
    file = create_upload_file()

    file.read = AsyncMock(
        side_effect=OSError("Disk/read failure")
    )

    with pytest.raises(InvalidUploadException):
        await process_document(file)

    assert file.file.closed


# --------------------------------------------------
# 5. Temporary file failures
# --------------------------------------------------

@pytest.mark.asyncio
async def test_temporary_file_creation_failure(monkeypatch):
    monkeypatch.setattr(
        loaders_service,
        "NamedTemporaryFile",
        MagicMock(side_effect=OSError("Cannot create temp file"))
    )

    file = create_upload_file()

    with pytest.raises(InvalidUploadException):
        await process_document(file)

    assert file.file.closed


# --------------------------------------------------
# 6. Document extraction failures
# --------------------------------------------------

@pytest.mark.asyncio
async def test_loader_raises_exception(monkeypatch):
    mock_loader(
        monkeypatch,
        "TextLoader",
        error=Exception("Parsing failed")
    )

    file = create_upload_file()

    with pytest.raises(InvalidUploadException):
        await process_document(file)

    assert file.file.closed


@pytest.mark.asyncio
async def test_loader_returns_empty_documents(monkeypatch):
    mock_loader(
        monkeypatch,
        "TextLoader",
        documents=[]
    )

    file = create_upload_file()

    with pytest.raises(InvalidUploadException):
        await process_document(file)

    assert file.file.closed


# --------------------------------------------------
# 7. Result and metadata validation
# --------------------------------------------------

@pytest.mark.asyncio
async def test_successful_document_processing(monkeypatch):
    mock_loader(
        monkeypatch,
        "TextLoader"
    )

    file = create_upload_file(
        filename="sample.txt",
        content=b"Document content"
    )

    result, metadata = await process_document(file)

    assert isinstance(result, list)
    assert isinstance(metadata, dict)

    assert len(result) == 2

    assert result[0]["page_content"] == "First page content"
    assert result[1]["page_content"] == "Second page content"


@pytest.mark.asyncio
async def test_document_metadata_preserved(monkeypatch):
    mock_loader(
        monkeypatch,
        "TextLoader"
    )

    file = create_upload_file(filename="sample.txt")

    result, metadata = await process_document(file)

    assert result[0]["metadata"]["page"] == 1
    assert result[1]["metadata"]["page"] == 2

    assert result[0]["metadata"]["source"] == "sample.txt"
    assert result[0]["metadata"]["filetype"] == "txt"


@pytest.mark.asyncio
async def test_document_id_consistency(monkeypatch):
    mock_loader(
        monkeypatch,
        "TextLoader"
    )

    file = create_upload_file()

    result, metadata = await process_document(file)

    document_id = metadata["document_id"]

    assert result[0]["metadata"]["document_id"] == document_id
    assert result[1]["metadata"]["document_id"] == document_id

    # Ensure the generated ID is a valid UUID.
    import uuid
    assert uuid.UUID(document_id)


@pytest.mark.asyncio
async def test_output_metadata_values(monkeypatch):
    mock_loader(
        monkeypatch,
        "TextLoader"
    )

    content = b"Hello DocuMind"

    file = create_upload_file(
        filename="sample.txt",
        content=content
    )

    result, metadata = await process_document(file)

    assert metadata["filename"] == "sample.txt"
    assert metadata["file_type"] == "txt"
    assert metadata["file_size"] == len(content)
    assert isinstance(metadata["document_id"], str)


# --------------------------------------------------
# 8. Resource cleanup
# --------------------------------------------------

@pytest.mark.asyncio
async def test_temporary_file_deleted_after_success(monkeypatch):
    constructor, loader = mock_loader(
        monkeypatch,
        "TextLoader"
    )

    file = create_upload_file()

    await process_document(file)

    temp_path = Path(constructor.call_args.args[0])

    assert not temp_path.exists()
    assert file.file.closed


@pytest.mark.asyncio
async def test_temporary_file_deleted_after_loader_failure(monkeypatch):
    constructor, loader = mock_loader(
        monkeypatch,
        "TextLoader",
        error=Exception("Parsing failed")
    )

    file = create_upload_file()

    with pytest.raises(InvalidUploadException):
        await process_document(file)

    temp_path = Path(constructor.call_args.args[0])

    assert not temp_path.exists()
    assert file.file.closed


@pytest.mark.asyncio
async def test_cleanup_failure_does_not_mask_processing_result(
    monkeypatch
):
    constructor, loader = mock_loader(
        monkeypatch,
        "TextLoader"
    )

    file = create_upload_file()

    original_unlink = Path.unlink

    def failing_unlink(self, *args, **kwargs):
        if self == Path(constructor.call_args.args[0]):
            raise OSError("Unable to delete temporary file")

        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", failing_unlink)

    result, metadata = await process_document(file)

    assert len(result) == 2
    assert metadata["filename"] == "test.txt"
    assert file.file.closed
