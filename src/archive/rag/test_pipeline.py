
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore

from rag.retrieval.retriever import Retriever
from rag.retrieval.llm_service import LLMService
from rag.retrieval.llm_service import build_prompt
from rag.rag_pipeline import RAGPipeline
from rag.retrieval.reranker import Reranker


# Initialize components
embedding_service = EmbeddingService()

vector_store = VectorStore(
    collection_name="pdf_collection",
    vector_size=embedding_service.dimension
)

retriever = Retriever(
    vector_store=vector_store,
    embedding_service=embedding_service
)

reranker = Reranker()
llm_service = LLMService()

rag = RAGPipeline(
    retriever=retriever,
    llm_service=llm_service,
    reranker=reranker
)

# Semantic search

try:
    # query = "What is Dubai?"
    # query = "Compare the hotels and attractions mentioned in the Las Vegas and Dubai brochures."
    query = """
    Which hotel has the most distinctive facilities
    in the Las Vegas and Dubai brochures?
    Explain your answer using the document descriptions.
    """


    ##Step 1: Test retrieval
    results = retriever.retrieve(query, top_k=5)


    print("\n========== RETRIEVED CHUNKS ==========")

    for i, result in enumerate(results, start=1):
        print(f"\nResult {i}")
        print("Score:", result["score"])
        print("Content:", result["content"])
        print("Metadata:", result["metadata"])

    # Step 2: Test complete RAG pipeline
    print("\n========== GENERATED ANSWER ==========")

    answer = rag.run(query)

    print(answer)

finally:
    vector_store.close()
