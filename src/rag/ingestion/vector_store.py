from qdrant_client import QdrantClient, models
from uuid import uuid5, NAMESPACE_URL
import os

class VectorStore:
    def __init__(self,collection_name = "pdf_collection",vector_size = 384):


        # self.client = QdrantClient(path='/Users/Sam/Documents/PROJECTS_RAG/qdrant_db')
        # self.client = QdrantClient(url="http://localhost:6333")
        self.client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"),
                                       check_compatibility=False)
        self.collection_name = collection_name
        self.vector_size = vector_size

         # Create collection if it doesn't exist
        if not self.client.collection_exists(collection_name=self.collection_name):
           self.client.create_collection(collection_name= self.collection_name,
                                        vectors_config=models.VectorParams(size=self.vector_size,
                                                                            distance=models.Distance.COSINE))
    def add_documents(self,chunk,vectors):
        if len(chunk) != len(vectors):
            raise ValueError("Chunks and vectors count mismatch")

        points =[]

        for chunk, vector in zip(chunk,vectors):
            metadata = dict(chunk.metadata)
            # Deterministic ID for each chunk
            identity = (
                f"{str(metadata.get('file_hash', ''))}:"
                f"{str(metadata.get('page', ''))}:"
                f"{str(chunk.page_content)}"
            )

            point_id = str(uuid5(NAMESPACE_URL, identity))

            payload = {'content':chunk.page_content,**metadata}

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name = self.collection_name,
            points =points
        )
        print('\n\n')
        print(f'payload:->>>>> {payload}')

        print(f"Stored {len(points)} vectors successfully!")



    def document_exists(self, file_hash: str) -> bool:
        """Check whether a PDF with this hash already exists in Qdrant."""

        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="file_hash",
                        match=models.MatchValue(value=file_hash)
                    )
                ]
            ),
            limit=1,
            with_payload=True,
            with_vectors=False
        )

        return len(results) > 0


    def delete_document(self, file_hash: str):
        """Delete all chunks belonging to a PDF using its file hash."""

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="file_hash",
                            match=models.MatchValue(value=file_hash)
                        )
                    ]
                )
            )
        )

        print(f"Deleted old document chunks for hash: {file_hash}")



    def get_document_hash(self, source: str):
        """Find the existing file hash for a PDF source."""

        results, _ = self.client.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(value=source)
                    )
                ]
            ),
            limit=1,
            with_payload=True,
            with_vectors=False
        )

        if results:
            return results[0].payload.get("file_hash")

        return None



    def get_all_document_sources(self):
        """Return all unique source paths stored in Qdrant."""
        sources = set()
        offset = None
        while True:
            records,offset  = self.client.scroll(
                collection_name=self.collection_name,
                limit =100,
                offset=offset,
                with_payload=["source"],
                with_vectors=False

            )
            for record in records:
                source = record.payload.get('source')
                if source:
                    sources.add(source)
            if offset is None:
                break
        return sources


    def close(self):
        self.client.close()






# if __name__ == "__main__":
#     BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
#     # print(f"\nBase directory: {BASE_DIR}\n")

#     ##########  load all the pdf ###########################################
#     pdf_dir = Path(BASE_DIR /'data')
#     ##Step 1: Load PDFs
#     result = load_pdf(pdf_dir)

#     ### Step 2: Chunk documents
#     docs = [Document(page_content=item['content'],
#                 metadata =item['metadata']) for item in result]
#     chunks = chunk_documents(docs)

#     ##step 3: Embed
#     embedding_service = EmbeddingService()
#     texts = [chunk.page_content for chunk in chunks]
#     vectors = embedding_service.embedding_documents(texts)

#     # # Step 4. Save in vector store  Initialize vector database
#     vector_store = VectorStore(collection_name = "pdf_collection",vector_size=embedding_service.dimension)

#     try:
#         # Store chunks and vectors
#         vector_store.add_documents(chunks, vectors)
#         info = vector_store.client.get_collection(
#             collection_name="pdf_collection"
#         )
#         print("Total vectors:", info.points_count)
#     finally:
#         vector_store.close()
