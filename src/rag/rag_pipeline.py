
from rag.retrieval.llm_service import build_prompt
from rag.retrieval.query_rewriter import QueryRewriter
from rag.retrieval.multi_query import MultiQueryRetriever
from rag.retrieval.mmr import MMRRetriever

class RAGPipeline:

    def __init__(self, retriever, bm25_retriever, rrf, llm_service, reranker):
        self.retriever = retriever
        self.bm25_retriever = bm25_retriever
        self.rrf = rrf
        self.llm_service = llm_service
        self.reranker = reranker

        # Initialize once instead of creating it for every question
        self.query_rewriter = QueryRewriter(self.llm_service)
        self.multi_query_retriever = MultiQueryRetriever(self.llm_service)
        self.embedding_service = self.retriever.embedding_service
        self.mmr = MMRRetriever(lambda_mult=0.5)

    def run(self, query: str,sources:list =None,  vector_top_k: int = 5,
                bm25_top_k: int = 5,
                fusion_top_k: int = 10,
                rerank_top_n: int = 10,
                chat_history: list = None):


        if chat_history is None:
            chat_history =  []
        # Step 1: Rewrite query using conversation history
        rewritten_query = self.query_rewriter.rewrite(
            query=query,
            chat_history=chat_history
        )
        # Step 2: Generate multiple search queries
        rewritten_multi_query = self.multi_query_retriever.generate_queries(query=rewritten_query)


        print("Original query:", query)
        print("Rewritten query:", rewritten_query)

        print("\nRewritten multi-query:", rewritten_multi_query)
        # Step 1: Multi-query retrieval
        vector_results, bm25_results = self.multi_query_retriever.retrieve(
            query=rewritten_query,
            retriever=self.retriever,
            bm25_retriever=self.bm25_retriever,
            sources=sources,
            vector_top_k=vector_top_k,
            bm25_top_k=bm25_top_k,
        )

        print(f"Unique vector chunks: {len(vector_results)}")
        print(f"Unique BM25 chunks: {len(bm25_results)}")

        # for query_index, result_list in enumerate(vector_results, start=1):
        #     print(f"\nVector results for Query {query_index}:")

            # for chunk in result_list:
            #     print("Content:", chunk.get("content"))


        # Step 3: Combine results using RRF
        hybrid_results = self.rrf.fuse(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=fusion_top_k
        )

        # Step 4: Check if any context was retrieved
        if not hybrid_results:
            return {
                "answer": "I don't know based on the provided documents.",
                "sources": []
            }

        # Step 5: Rerank combined results
        reranked_chunks = self.reranker.rerank(
            query=rewritten_query,
            retrieved_chunks=hybrid_results,
            top_n=rerank_top_n
        )
        # Step 6: Generate embeddings for all reranked chunks
        chunk_texts = [chunk["content"] for chunk in reranked_chunks]
        chunk_embeddings = self.embedding_service.embedding_documents(chunk_texts)
        for chunk, embedding in zip(reranked_chunks, chunk_embeddings):
            chunk["embedding"] = embedding

        # Step 7: Generate embedding for original user query
        query_embedding = self.embedding_service.embed_query(rewritten_query)
        # Step 8: Apply MMR
        selected_chunks = self.mmr.retrieve(
            query_embedding=query_embedding,
            retrieved_chunks=reranked_chunks,
            top_k=3,
            relevance_threshold=0.2
        )
        # print("\nMMR selected chunks:")
        # for chunk in selected_chunks:
        #     print(chunk["content"])

        # Step 6: Build prompt
        prompt = build_prompt(
            query=rewritten_query,
            retrieved_chunks=selected_chunks
        )

        # Step 7: Generate answer
        answer = self.llm_service.generate(prompt)

        # Step 8: Extract sources
        sources = []

        for index, chunk in enumerate(selected_chunks, start=1):
            metadata = chunk["metadata"]

            sources.append({
                "citation": f"[{index}]",
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "score": chunk.get("score"),
                "bm25_score": chunk.get("bm25_score"),
                "rrf_score": chunk.get("rrf_score"),
                "rerank_score": chunk.get("rerank_score"),
                "content": chunk.get("content")
            })

            # print("\nSOURCE CITATIONS:")
            unique_sources = set()
            for source in sources:
                citation = (
                    source["source"],
                    source["page"]
                )
                if citation not in unique_sources:
                    unique_sources.add(citation)

                    # print(
                    #     f"[{len(unique_sources)}] "
                    #     f"{source['source']} "
                    #     f"(Page {source['page']})"
                    # )

        return {
            "answer": answer,
            "sources": sources
        }




        # # Step 1: Semantic search
        # vector_results = self.retriever.retrieve(
        #     query=query,
        #     top_k=vector_top_k,
        #     score_threshold=0.3,
        #     sources = sources
        # )

        # # Step 2: Keyword search
        # bm25_results = self.bm25_retriever.retrieve(
        #     query=query,
        #     top_k=bm25_top_k,
        #     sources=sources
        # )
