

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
