import numpy as np

#MMR = Maximal Marginal Relevance.

class MMRRetriever:
    def __init__(self,lambda_mult=0.5):
        self.lambda_mult = lambda_mult

    def retrieve(self, query_embedding,retrieved_chunks,top_k = 3, relevance_threshold=0.4):
        if not retrieved_chunks:
            return []
        selected_chunks = []
        remaining_chunks = retrieved_chunks.copy()

        # Normalize query embedding
        query_embedding = np.array(query_embedding)

        while remaining_chunks and len(selected_chunks) < top_k:
            mmr_scores = []
            # print("\nCurrently selected:")
            # for selected in selected_chunks:
            #     print(selected["content"][:50])
            # print("\nEvaluating remaining chunks:")
            for chunk in remaining_chunks:
                chunk_embedding = np.array(chunk["embedding"])
                # Relevance to original question
                relevance = np.dot(query_embedding, chunk_embedding) / (
                    np.linalg.norm(query_embedding) *
                    np.linalg.norm(chunk_embedding)
                )
                if relevance < relevance_threshold:
                    continue
                # Similarity to already selected chunks
                if selected_chunks:
                    similarities = []
                    for selected in selected_chunks:
                        selected_embedding = np.array(selected["embedding"])
                        similarity = np.dot(
                            chunk_embedding,
                            selected_embedding
                        ) / (
                            np.linalg.norm(chunk_embedding) *
                            np.linalg.norm(selected_embedding)
                        )
                        similarities.append(similarity)

                    diversity = max(similarities)
                else:
                    diversity = 0

                # MMR calculation
                mmr_score = (
                    self.lambda_mult * relevance
                    - (1 - self.lambda_mult) * diversity
                )
                mmr_scores.append(mmr_score)


                # print(
                #     f"Content: {chunk['content'][:50]} | "
                #     f"Relevance: {relevance:.4f} | "
                #     f"Diversity penalty: {diversity:.4f} | "
                #     f"MMR: {mmr_score:.4f}"
                # )
            # Select chunk with highest MMR score
            if not mmr_scores:
                break
            best_index = int(np.argmax(mmr_scores))
            selected_chunk = remaining_chunks.pop(best_index)
            selected_chunks.append(selected_chunk)

            # print("\nFinal MMR selection:")
            # for chunk in selected_chunks:
            #     print(chunk["content"][:80])

        return selected_chunks


######################################################
# mmr = MMRRetriever(lambda_mult=0.5)
# from rag.ingestion.embedding_model import EmbeddingService
# embedding_service = EmbeddingService()
# # Generate embeddings using your existing embedding model
# query_embedding = embedding_service.embed_query(
#     "Which Dubai hotel has a waterpark?"
# )
# chunks = [
#     {
#         "content": "Lost City Hotel has a waterpark and aquarium.",
#         "embedding": embedding_service.embed_query(
#             "Lost City Hotel has a waterpark and aquarium."
#         )
#     },
#     {
#         "content": "Lost City Hotel has water slides and a large waterpark.",
#         "embedding": embedding_service.embed_query(
#             "Lost City Hotel has water slides and a large waterpark."
#         )
#     },
#     {
#         "content": "Atlantis Hotel offers family activities and a waterpark.",
#         "embedding": embedding_service.embed_query(
#             "Atlantis Hotel offers family activities and a waterpark."
#         )
#     }
# ]

# results = mmr.retrieve(
#     query_embedding=query_embedding,
#     retrieved_chunks=chunks,
#     top_k=2
# )

# for chunk in results:
#     print(chunk["content"])
