
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore
from rag.retrieval.retriever import Retriever

from rag.retrieval.llm_service import LLMService
from rag.retrieval.reranker import Reranker

# Initialize existing components
embedding_service = EmbeddingService()
vector_store = VectorStore()
retriever = Retriever(vector_store=vector_store,embedding_service=embedding_service)
reranker = Reranker()


try:
    # Test question
    # question = "Which Dubai hotel has a waterpark?"
    question = "Which Las Vegas hotel offers live entertainment?"

    # 1. Retrieve relevant context
    retrieved_chunks = retriever.retrieve(
        query=question,
        top_k=5, score_threshold=0.0
    )

    contexts = [
        chunk["content"]
        for chunk in retrieved_chunks
        if chunk.get("content")
    ]

    print("Length of Retrieved chunks:", len(contexts))
    print("Retrieved chunks:", contexts)

    print(retrieved_chunks)

    print("\nBEFORE RERANKING")
    for i, chunk in enumerate(retrieved_chunks,start=1):
        print(f"\nRank: {i}")
        print("Qdrant score:", chunk["score"])
        print("Content:", chunk["content"])

    # # Rerank retrieved chunks
    reranked_chunks = reranker.rerank(query = question,retrieved_chunks=retrieved_chunks,top_n=3)

    print("\nAFTER RERANKING")

    for i, chunk in enumerate(reranked_chunks, 1):
        print(f"\nRank: {i}")
        print("Rerank score:", chunk["rerank_score"])
        print("Qdrant score:", chunk["score"])
        print("Content:", chunk["content"])
finally:
    vector_store.close()
