import  re

class MultiQueryRetriever:
    def __init__(self,llm_service):
        self.llm_service = llm_service

    def generate_queries(self,query:str, no_queries:int =3):
        prompt = f"""
        Generate {no_queries} different search queries
        for the user's question.

        Rules:
        - Preserve the original intent.
        - Use different wording and relevant synonyms.
        - Do not answer the question.
        - Return only the search queries, one per line.
        - Do not include numbering.

        Original question: {query}
        """
        response = self.llm_service.generate(prompt)
        queries = [line.strip() for line in response.splitlines() if line.strip()]
                # Remove numbering or bullets if the LLM includes them
        queries = [
            re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", q).strip()
            for q in queries
        ]

        # Keep unique queries and include the original question
        unique_queries = list(dict.fromkeys(
            [query] + [q for q in queries if q]
        ))

        return unique_queries[:no_queries + 1]



    def retrieve(
        self,
        query,
        retriever,
        bm25_retriever,
        sources=None,
        vector_top_k=5,
        bm25_top_k=5,
        queries=None
    ):
        if queries is None:
            queries = self.generate_queries(query)

        all_vector_results = []
        all_bm25_results = []

        for search_query in queries:

            vector_results = retriever.retrieve(
                query=search_query,
                top_k=vector_top_k,
                score_threshold=0.3,
                sources=sources
            )

            bm25_results = bm25_retriever.retrieve(
                query=search_query,
                top_k=bm25_top_k,
                sources=sources
            )

            print(f"\nQuery: {search_query}")
            # print(f"Vector results: {len(vector_results)}")
            # print(f"BM25 results: {len(bm25_results)}")

            # Preserve each query's ranked result list
            all_vector_results.append(vector_results)
            all_bm25_results.append(bm25_results)

        return all_vector_results, all_bm25_results


    # def retrieve(self, query, retriever, bm25_retriever,
    #          sources=None, vector_top_k=5, bm25_top_k=5):
    #     queries = self.generate_queries(query)

    #     all_vector_results = []
    #     all_bm25_results = []

    #     for search_query in queries:
    #                 # Vector search
    #         vector_results = retriever.retrieve(
    #             query=search_query,
    #             top_k=vector_top_k,
    #             score_threshold=0.3,
    #             sources=sources
    #         )

    #         # BM25 search
    #         bm25_results = bm25_retriever.retrieve(
    #             query=search_query,
    #             top_k=bm25_top_k,
    #             sources=sources
    #         )

    #         print(f"\nQuery: {search_query}")
    #         print(f"Vector results: {len(vector_results)}")
    #         print(f"BM25 results: {len(bm25_results)}")
    #         all_vector_results.extend(vector_results)
    #         all_bm25_results.extend(bm25_results)


        # def remove_duplicates(results):

        #     unique_results = {}
        #     for chunk in results:
        #         metadata = chunk["metadata"]
        #         key = (
        #             metadata.get("source"),
        #             chunk.get("content")
        #         )

        #         if key not in unique_results:
        #             chunk = chunk.copy()
        #             chunk["query_frequency"] = 1
        #             unique_results[key] = chunk

        #         else:
        #             unique_results[key]["query_frequency"] += 1

        #     return list(unique_results.values())


        # unique_vector_results = remove_duplicates(all_vector_results)
        # unique_bm25_results = remove_duplicates(all_bm25_results)

        # return unique_vector_results, unique_bm25_results


#########################################

# from rag.retrieval.llm_service import LLMService
# # from rag.retrieval.multi_query import MultiQueryRetriever

# llm_service = LLMService()

# multi_query = MultiQueryRetriever(llm_service)

# query = "Which Dubai hotel has water rides for kids?"

# queries = multi_query.generate_queries(query)

# for index, item in enumerate(queries, start=1):
#     print(f"{index}. {item}")
