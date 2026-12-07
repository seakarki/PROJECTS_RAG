from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self,model_name:str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
        self.model=CrossEncoder(model_name)

    def rerank(self,query:str,retrieved_chunks:list,top_n:int =5) -> list:
        if not retrieved_chunks:
            return []
        pairs = [(query,chunk['content']) for chunk in retrieved_chunks]

        scores = self.model.predict(pairs)

        reranked_chunks=[]
        for chunk, score in zip(retrieved_chunks,scores):
            chunk = chunk.copy()
            chunk['rerank_score'] = score
            reranked_chunks.append(chunk)

        reranked_chunks.sort(key=lambda x: x['rerank_score'],reverse=True)
        return reranked_chunks[:top_n]
















# from rag.retrieval.reranker import Reranker
# reranker = Reranker()
# print("Reranker initialized successfully")
