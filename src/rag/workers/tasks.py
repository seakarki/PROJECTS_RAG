from pathlib import Path

from langchain_core.documents import Document

from rag.workers.celery_app import celery_app
from rag.ingestion.load_data import load_documents, delete_removed_documents
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore
from rag.ingestion.chunking import chunk_documents


@celery_app.task
def ingest_documents():

    BASE_DIR = Path(__file__).resolve().parents[3]
    pdf_dir = BASE_DIR / "data"

    vector_store = None

    try:
        embedding_service = EmbeddingService()

        vector_store = VectorStore(
            collection_name="pdf_collection",
            vector_size=embedding_service.dimension
        )

        result = load_documents(
            pdf_dir=pdf_dir,
            vector_store=vector_store
        )

        delete_removed_documents(
            pdf_dir=pdf_dir,
            vector_store=vector_store
        )

        if not result:
            return {"message": "No new documents to process"}

        docs = [
            Document(
                page_content=item["content"],
                metadata=item["metadata"]
            )
            for item in result
        ]

        chunks = chunk_documents(docs)

        if not chunks:
            return {"message": "No chunks generated"}

        texts = [chunk.page_content for chunk in chunks]

        vectors = embedding_service.embedding_documents(texts)

        vector_store.add_documents(chunks, vectors)

        old_hashes = {
            chunk.metadata.get("old_hash")
            for chunk in chunks
            if chunk.metadata.get("old_hash")
        }

        for old_hash in old_hashes:
            vector_store.delete_document(old_hash)

        info = vector_store.client.get_collection(
            collection_name="pdf_collection"
        )

        return {
            "message": "Ingestion completed",
            "pages_processed": len(result),
            "chunks_generated": len(chunks),
            "total_vectors": info.points_count
        }

    finally:
        if vector_store is not None:
            vector_store.close()
