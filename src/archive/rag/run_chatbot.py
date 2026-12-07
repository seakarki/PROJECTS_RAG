
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore

from rag.retrieval.retriever import Retriever
from rag.retrieval.llm_service import LLMService
from rag.rag_pipeline. import RAGPipeline


# Initialize services
embedding_service = EmbeddingService()

vector_store = VectorStore(
    collection_name="pdf_collection",
    vector_size=embedding_service.dimension
)

retriever = Retriever(
    vector_store=vector_store,
    embedding_service=embedding_service
)

llm_service = LLMService()

# Initialize RAG pipeline
rag = RAGPipeline(
    retriever=retriever,
    llm_service=llm_service
)

try:
    while True:
        query=input("User:") #"what is las vegas?"
        if query in ['exit','close']:
            break
        answer = rag.run(query)
        print("\nAnswer:", answer)

finally:
    vector_store.close()
