
from qdrant_client import models

class Retriever:
    def __init__(self,vector_store,embedding_service):
        self.vector_store = vector_store
        self.embedding_service = embedding_service

    def retrieve(self,query:str,top_k:int = 5,score_threshold: float = 0.5,sources:list =None):
        "retrieve the context based on query"
        # Step 1: Convert user query into vector
        query_vector = self.embedding_service.embed_query(query)

         # Step 2: Search Qdrant
        query_filter = None
        if sources:
            query_filter = models.Filter(
                must = [models.FieldCondition(key = 'source',match=models.MatchAny(any=sources))]
            )
        results = self.vector_store.client.query_points(collection_name = self.vector_store.collection_name,
                                                         query = query_vector,
                                                         limit = top_k,
                                                         with_payload = True,with_vectors=True,
                                                         query_filter= query_filter
                                                         ).points
        # Step 3: Extract relevant content
        retrieved_chunks = []

        for result in results:
            if result.score < score_threshold:
                continue
            retrieved_chunks.append({
                'content': result.payload['content'],
                'metadata':{
                    key:value for key, value in result.payload.items() if key != 'content'
                },
                'score':result.score,
                 'embedding': result.vector
            })


        return retrieved_chunks







#############TEST #########################

# retriever = Retriever(vector_store= vector_store,embedding_service=embedding_service)

# try:
#     query = 'what is Dubai'
#     results = retriever.retrieve(query=query, top_k=5)
#     print(f'\n User Question: {query}')

#     for index, result in enumerate(results,start=1):
#         print(f"\nResult {index}")
#         print("Score:", result["score"])
#         print("Content:", result["content"])
#         print("Metadata:", result["metadata"])
# finally:
#     vector_store.close()
