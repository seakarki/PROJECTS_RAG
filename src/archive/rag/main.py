
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore

from rag.retrieval.retriever import Retriever
from rag.retrieval.bm25_retriever import BM25Retriever
from rag.retrieval.rrf import RRFFusion
from rag.retrieval.reranker import Reranker
from rag.retrieval.llm_service import LLMService

from rag.rag_pipeline import RAGPipeline


def main():

    # Step 1: Initialize Vector Store
    vector_store = VectorStore()

    try:
        # Step 2: Initialize Embedding Service
        embedding_service = EmbeddingService()

        # Step 3: Initialize Semantic Retriever
        retriever = Retriever(
            vector_store=vector_store,
            embedding_service=embedding_service
        )

        # Step 4: Initialize BM25 Retriever
        bm25_retriever = BM25Retriever(
            vector_store=vector_store
        )

        # Build BM25 index once
        bm25_retriever.build_index()



        # Step 5: Initialize RRF
        rrf = RRFFusion(k=60)

        # Step 6: Initialize CrossEncoder Reranker
        reranker = Reranker()

        # Step 7: Initialize LLM Service
        llm_service = LLMService()

        # Step 8: Initialize RAG Pipeline
        rag_pipeline = RAGPipeline(
            retriever=retriever,
            bm25_retriever=bm25_retriever,
            rrf=rrf,
            llm_service=llm_service,
            reranker=reranker,
        )

        # Step 9: Ask a question
        # query = "What hotels are available?"

        # result = rag_pipeline.run(query)

        questions = [
            # "Which Dubai hotel has a waterpark?",
            "Compare hotels in Dubai and Las Vegas.",
            # "Which hotel has a swimming pool on Mars?"
        ]


        for question in questions:
            result = rag_pipeline.run(
                query=question,
                vector_top_k=10,
                bm25_top_k=10,
                fusion_top_k=10,
                rerank_top_n=3
            )
        # result = rag_pipeline.run(
        #     query= questions, #"Which Dubai hotel has water rides for kids?",
        #     # sources=[
        #     #     # "/Users/Sam/Documents/PROJECTS_RAG/data/Dubai Brochure.pdf",
        #     #     # "/Users/Sam/Documents/PROJECTS_RAG/data/Las Vegas Brochure.pdf"
        #     # ],
        #         vector_top_k=10,
        #         bm25_top_k=10,
        #         fusion_top_k=10,
        #         rerank_top_n=3
        # )

            # # Step 10: Display answer
            print("\n========== RAG ANSWER ==========")
            print(result["answer"])


            print("\nSOURCE CITATIONS:")
            for source in result["sources"]:
                print(
                    f"{source['citation']} "
                    f"{source['source']} "
                    f"(Page {source['page']})"
                )

        # # Step 11: Display sources
        # print("\n========== SOURCES ==========")

        # for source in result["sources"]:
        #     print(f"\nSource: {source['source']}")
        #     print(f"Page: {source['page']}")
        #     print(f"Vector Score: {source['score']}")
        #     print(f"BM25 Score: {source['bm25_score']}")
        #     print(f"RRF Score: {source['rrf_score']}")
        #     print(f"Rerank Score: {source['rerank_score']}")
        #     print(f"Content: {source['content']}")

    finally:
        vector_store.client.close()


if __name__ == "__main__":
    main()
