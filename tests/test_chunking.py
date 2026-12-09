
from langchain_core.documents import Document

from src.rag.ingestion.chunking import chunk_documents


def test_chunk_documents_returns_chunks():
    document = Document(
        page_content="This is a test sentence. " * 100,
        metadata={"source": "test.pdf"}
    )

    chunks = chunk_documents([document])

    assert len(chunks) > 1
    assert all(isinstance(chunk, Document) for chunk in chunks)


def test_chunk_documents_preserves_metadata():
    document = Document(
        page_content="Test content. " * 100,
        metadata={"source": "test.pdf", "page": 1}
    )

    chunks = chunk_documents([document])

    assert all(chunk.metadata["source"] == "test.pdf" for chunk in chunks)
    assert all(chunk.metadata["page"] == 1 for chunk in chunks)


def test_chunk_documents_handles_empty_input():
    chunks = chunk_documents([])

    assert chunks == []

def test_chunk_size_and_overlap():
    document = Document(
        page_content="A" * 1200,
        metadata={"source": "test.txt"}
    )

    chunks = chunk_documents([document])

    # No chunk should exceed 500 characters
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)

    # Consecutive chunks should overlap
    assert chunks[0].page_content[-100:] == chunks[1].page_content[:100]