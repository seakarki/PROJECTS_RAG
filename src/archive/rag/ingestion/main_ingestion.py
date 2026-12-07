
from pathlib import Path
from langchain_core.documents import Document

from rag.ingestion.load_data import load_documents,delete_removed_documents
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore
from rag.ingestion.chunking import chunk_documents


def main():

    # Step 1: Locate PDF directory
    BASE_DIR = Path(__file__).resolve().parents[3]
    pdf_dir = BASE_DIR / "data"

    vector_store = None

    try:
        # Step 2: Initialize embedding service
        embedding_service = EmbeddingService()

        # Step 3: Initialize Qdrant
        vector_store = VectorStore(
            collection_name="pdf_collection",
            vector_size=embedding_service.dimension
        )

        # Step 4: Load new PDFs and check duplicates
        result = load_documents(
            pdf_dir=pdf_dir,
            vector_store=vector_store
        )
        delete_removed_documents(pdf_dir=pdf_dir,vector_store=vector_store)

        if not result:
            print("\nNo new PDFs to process.")
            return


        # Step 5: Convert extracted data into Documents
        docs = [
            Document(
                page_content=item["content"],
                metadata=item["metadata"]
            )
            for item in result
        ]

        # Step 6: Chunk documents
        chunks = chunk_documents(docs)

        if not chunks:
            print("\nNo chunks generated.")
            return

        # Step 7: Generate embeddings
        texts = [chunk.page_content for chunk in chunks]

        vectors = embedding_service.embedding_documents(texts)

        # Step 8: Store chunks and embeddings in Qdrant
        vector_store.add_documents(chunks, vectors)

        # Delete old versions only after new chunks are stored
        old_hashes = {
                chunk.metadata.get('old_hash') for chunk in chunks if chunk.metadata.get('old_hash')
        }
        for old_hash in old_hashes:
            vector_store.delete_document(old_hash)

        # Step 9: Display collection information
        info = vector_store.client.get_collection(
            collection_name="pdf_collection"
        )

        print("\n========== INGESTION SUMMARY ==========")
        print(f"New PDFs processed: {len(result)} pages")
        print(f"Chunks generated: {len(chunks)}")
        print(f"Total vectors in Qdrant: {info.points_count}")

    except Exception as e:
        print(f"\nIngestion failed: {e}")
        raise

    finally:
        if vector_store is not None:
            vector_store.close()


if __name__ == "__main__":
    main()
