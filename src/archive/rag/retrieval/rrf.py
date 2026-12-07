

class RRFFusion:
    def __init__(self,k= 60):
        self.k = k


    def fuse(self, vector_results, bm25_results, top_k=5):

        fused_scores = {}

        # Process all Vector Search result lists
        for result_list in vector_results:
            for rank, chunk in enumerate(result_list, start=1):

                identity = chunk["content"]

                if identity not in fused_scores:
                    fused_scores[identity] = {
                        "chunk": chunk.copy(),
                        "rrf_score": 0.0
                    }

                fused_scores[identity]["rrf_score"] += 1 / (self.k + rank)

        # Process all BM25 result lists
        for result_list in bm25_results:
            for rank, chunk in enumerate(result_list, start=1):

                identity = chunk["content"]

                if identity not in fused_scores:
                    fused_scores[identity] = {
                        "chunk": chunk.copy(),
                        "rrf_score": 0.0
                    }

                fused_scores[identity]["chunk"]["bm25_score"] = chunk.get("bm25_score")

                fused_scores[identity]["rrf_score"] += 1 / (self.k + rank)

        # Sort by combined RRF score
        ranked_chunks = sorted(
            fused_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        # Return top K unique chunks
        results = []

        for item in ranked_chunks[:top_k]:
            chunk = item["chunk"].copy()
            chunk["rrf_score"] = item["rrf_score"]
            results.append(chunk)

        return results

    # def fuse(self,vector_results,bm25_results,top_k = 5 ):
    #     # Step 1: Store combined RRF scores
    #     fused_scores = {}
    #     # Step 2: Process Vector Search results
    #     for rank, chunk in enumerate(vector_results, start=1):
    #         identity = chunk['content']
    #         if identity not in fused_scores:
    #             fused_scores[identity] = {
    #                 'chunk': chunk,
    #                 'rrf_score': 0.0
    #             }
    #         fused_scores[identity]['rrf_score'] += 1/(self.k + rank)

    #     # Step 3: Process BM25 results
    #     for rank,chunk in enumerate(bm25_results,start=1):
    #         identity = chunk['content']
    #         if identity not in fused_scores:
    #             fused_scores[identity] = {
    #                 'chunk':chunk,
    #                 'rrf_score':  0.0
    #             }
    #         fused_scores[identity]["chunk"]["bm25_score"] = chunk.get("bm25_score")

    #         fused_scores[identity]['rrf_score'] += 1/(self.k+rank)

    #     # Step 4: Sort by combined RRF score
    #     ranked_chunks = sorted(
    #         fused_scores.values(),key = lambda x: x['rrf_score'],reverse=True)

    #     # Step 5: Return top K chunks
    #     results = []
    #     for item in ranked_chunks[:top_k]:
    #         chunk  = item['chunk'].copy()
    #         chunk['rrf_score'] = item['rrf_score']
    #         results.append(chunk)

    #     return results

###########################TEST ####################################
# from rag.retrieval.rrf import RRFFusion

# vector_results = [
#     {"content": "Hotel A has an aquarium."},
#     {"content": "Hotel B has a swimming pool."},
#     {"content": "Hotel C has restaurants."}
# ]

# bm25_results = [
#     {"content": "Hotel B has a swimming pool."},
#     {"content": "Hotel A has an aquarium."},
#     {"content": "Hotel D has live entertainment."}
# ]




# rrf = RRFFusion(k=60)

# results = rrf.fuse(
#     vector_results=vector_results,
#     bm25_results=bm25_results,
#     top_k=3
# )

# for result in results:
#     print(result["content"], result["rrf_score"])
