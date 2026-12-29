
import pytest
from unittest.mock import MagicMock

from langchain_core.documents import Document

from app.services import splitters_service
from app.services.splitters_service import split_documents

from app.exceptions.myExceptions import DocumentSplittingException


# --------------------------------------------------
# 1. Input validation and conversion
# --------------------------------------------------

def test_empty_document_list():
    with pytest.raises(DocumentSplittingException):
        split_documents([])


def test_dictionary_converted_into_document():
    documents = [
        {
            "page_content": "Hello DocuMind",
            "metadata": {"source": "test.txt"}
        }
    ]

    chunks = split_documents(documents)

    assert all(isinstance(chunk, Document) for chunk in chunks)
    assert chunks[0].page_content == "Hello DocuMind"


def test_missing_page_content():
    documents = [
        {
            "metadata": {"source": "test.txt"}
        }
    ]

    with pytest.raises(KeyError):
        split_documents(documents)


def test_missing_metadata():
    documents = [
        {
            "page_content": "Hello DocuMind"
        }
    ]

    with pytest.raises(KeyError):
        split_documents(documents)


# --------------------------------------------------
# 2. Document splitting behavior
# --------------------------------------------------

def test_short_document():
    documents = [
        {
            "page_content": "This is a short document.",
            "metadata": {"source": "test.txt"}
        }
    ]

    chunks = split_documents(documents)

    assert len(chunks) == 1
    assert chunks[0].page_content == "This is a short document."


def test_long_document_splits_into_multiple_chunks():
    documents = [
        {
            "page_content": "A " * 1500,
            "metadata": {"source": "test.txt"}
        }
    ]

    chunks = split_documents(documents)

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk.page_content) <= 1000


def test_multiple_documents_are_processed():
    documents = [
        {
            "page_content": "First document.",
            "metadata": {"source": "first.txt"}
        },
        {
            "page_content": "Second document.",
            "metadata": {"source": "second.txt"}
        }
    ]

    chunks = split_documents(documents)

    assert len(chunks) == 2

    assert chunks[0].page_content == "First document."
    assert chunks[1].page_content == "Second document."


# --------------------------------------------------
# 3. Chunk configuration
# --------------------------------------------------

def test_splitter_configuration(monkeypatch):
    mock_splitter = MagicMock()

    mock_splitter.split_documents.return_value = [
        Document(
            page_content="Test content",
            metadata={"source": "test.txt"}
        )
    ]

    mock_constructor = MagicMock(return_value=mock_splitter)

    monkeypatch.setattr(
        splitters_service,
        "RecursiveCharacterTextSplitter",
        mock_constructor
    )

    documents = [
        {
            "page_content": "Test content",
            "metadata": {"source": "test.txt"}
        }
    ]

    split_documents(documents)

    mock_constructor.assert_called_once_with(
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
            " "
        ],
        length_function=len,
        is_separator_regex=False
    )


def test_chunk_overlap():
    documents = [
        {
            "page_content": " ".join(
                f"This is sentence number {i}." for i in range(200)
            ),
            "metadata": {"source": "test.txt"}
        }
    ]

    chunks = split_documents(documents)

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        assert any(
            sentence in current.page_content
            for sentence in previous.page_content.split(". ")
            if sentence
        )


# --------------------------------------------------
# 4. Metadata preservation
# --------------------------------------------------

def test_metadata_preserved():
    metadata = {
        "source": "test.txt",
        "document_id": "12345",
        "page": 1
    }

    documents = [
        {
            "page_content": "Document content",
            "metadata": metadata
        }
    ]

    chunks = split_documents(documents)

    assert chunks[0].metadata == metadata


def test_metadata_preserved_across_multiple_chunks():
    metadata = {
        "source": "test.txt",
        "document_id": "12345"
    }

    documents = [
        {
            "page_content": "This is a sample sentence. " * 100,
            "metadata": metadata
        }
    ]

    chunks = split_documents(documents)

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk.metadata == metadata


# --------------------------------------------------
# 5. Empty and whitespace-only content
# --------------------------------------------------

@pytest.mark.parametrize(
    "content",
    [
        "",
        " ",
        "\n",
        "\t",
        "   \n   \t   "
    ]
)
def test_whitespace_only_content_rejected(content):
    documents = [
        {
            "page_content": content,
            "metadata": {"source": "test.txt"}
        }
    ]

    with pytest.raises(DocumentSplittingException):
        split_documents(documents)


def test_empty_chunks_removed(monkeypatch):
    mock_splitter = MagicMock()

    mock_splitter.split_documents.return_value = [
        Document(
            page_content="Valid content",
            metadata={"source": "test.txt"}
        ),
        Document(
            page_content="   ",
            metadata={"source": "test.txt"}
        ),
        Document(
            page_content="\n",
            metadata={"source": "test.txt"}
        )
    ]

    monkeypatch.setattr(
        splitters_service,
        "RecursiveCharacterTextSplitter",
        MagicMock(return_value=mock_splitter)
    )

    documents = [
        {
            "page_content": "Original content",
            "metadata": {"source": "test.txt"}
        }
    ]

    chunks = split_documents(documents)

    assert len(chunks) == 1
    assert chunks[0].page_content == "Valid content"


# --------------------------------------------------
# 6. Splitting failures
# --------------------------------------------------

def test_splitter_exception_handled(monkeypatch):
    mock_splitter = MagicMock()

    mock_splitter.split_documents.side_effect = Exception(
        "Splitting failed"
    )

    monkeypatch.setattr(
        splitters_service,
        "RecursiveCharacterTextSplitter",
        MagicMock(return_value=mock_splitter)
    )

    documents = [
        {
            "page_content": "Test content",
            "metadata": {"source": "test.txt"}
        }
    ]

    with pytest.raises(DocumentSplittingException) as exc_info:
        split_documents(documents)

    assert exc_info.value.status_code == 500


def test_no_valid_chunks_generated(monkeypatch):
    mock_splitter = MagicMock()

    mock_splitter.split_documents.return_value = []

    monkeypatch.setattr(
        splitters_service,
        "RecursiveCharacterTextSplitter",
        MagicMock(return_value=mock_splitter)
    )

    documents = [
        {
            "page_content": "Test content",
            "metadata": {"source": "test.txt"}
        }
    ]

    with pytest.raises(DocumentSplittingException) as exc_info:
        split_documents(documents)

    assert exc_info.value.status_code == 422


# --------------------------------------------------
# 7. Output validation
# --------------------------------------------------

def test_output_is_list_of_documents():
    documents = [
        {
            "page_content": "Hello DocuMind",
            "metadata": {"source": "test.txt"}
        }
    ]

    chunks = split_documents(documents)

    assert isinstance(chunks, list)
    assert all(isinstance(chunk, Document) for chunk in chunks)


def test_valid_chunks_contain_non_whitespace_content():
    documents = [
        {
            "page_content": "First paragraph.\n\nSecond paragraph.",
            "metadata": {"source": "test.txt"}
        }
    ]

    chunks = split_documents(documents)

    for chunk in chunks:
        assert chunk.page_content.strip()
