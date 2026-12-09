
from unittest.mock import MagicMock, patch

from src.rag.rag_pipeline import RAGPipeline



def create_pipeline():
    retriever = MagicMock()
    retriever.embedding_service = MagicMock()

    with patch("src.rag.rag_pipeline.MultiQueryRetriever") as mock_multi:
        mock_multi.return_value = MagicMock()

        pipeline = RAGPipeline(
            retriever=retriever,
            bm25_retriever=MagicMock(),
            rrf=MagicMock(),
            llm_service=MagicMock(),
            reranker=MagicMock(),
        )

    return pipeline



def test_pipeline_returns_fallback_when_no_documents():
    pipeline = create_pipeline()

    pipeline.multi_query_retriever.retrieve.return_value = ([], [])
    pipeline.rrf.fuse.return_value = []

    result = pipeline.run("What is RAG?")

    assert result["answer"] == "I don't know based on the provided documents."
    assert result["sources"] == []


def test_pipeline_returns_answer_and_sources():
    pipeline = create_pipeline()

    chunk = {
        "content": "RAG combines retrieval with generation.",
        "metadata": {"source": "test.pdf", "page": 1},
        "score": 0.9,
        "rrf_score": 0.8,
        "rerank_score": 0.95,
    }

    pipeline.multi_query_retriever.retrieve.return_value = ([chunk], [chunk])
    pipeline.rrf.fuse.return_value = [chunk]
    pipeline.reranker.rerank.return_value = [chunk]

    pipeline.embedding_service.embedding_documents.return_value = [[0.1, 0.2]]
    pipeline.embedding_service.embed_query.return_value = [0.1, 0.2]

    with patch("src.rag.rag_pipeline.build_prompt", return_value="Test prompt"):
        pipeline.llm_service.generate.return_value = "RAG combines retrieval and generation."

        result = pipeline.run("What is RAG?")

    assert result["answer"] == "RAG combines retrieval and generation."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == "test.pdf"
