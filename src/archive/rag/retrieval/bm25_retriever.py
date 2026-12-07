from rank_bm25 import BM25Okapi
import re

class BM25Retriever:
    def __init__(self,vector_store):
        self.vector_store = vector_store
        self.documents = []
        self.bm25 = None

    def _tokenize(self,text):
            return re.findall(r"\b\w+\b",text.lower())


    def build_index(self):
        self.documents = []
        offset = None

        while True:
            records, offset = self.vector_store.client.scroll(
                collection_name=self.vector_store.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for record in records:
                self.documents.append({
                    "content": record.payload["content"],
                    "metadata": {
                        key: value
                        for key, value in record.payload.items()
                        if key != "content"
                    }
                })

            if offset is None:
                break

        if not self.documents:
            self.bm25 = None
            print("No documents available to build BM25 index.")
            return

        tokenized_documents = [
            self._tokenize(doc["content"])
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        print(f"BM25 index built with {len(self.documents)} documents")



    def retrieve(self,query:str,top_k:int = 5,sources: list =None):
        if self.bm25 is None:
            raise ValueError("BM25 index has not been built")
        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        ranked_indices = scores.argsort()[::-1][:top_k]

        # Filter documents by source, if provided
        candidate_indices = []
        for index,doc in enumerate(self.documents):
            if sources and doc['metadata'].get('source') not in sources:
                    continue
            candidate_indices.append(index)

        # print("\nEligible sources:")
        # for index in candidate_indices:
        #     print(self.documents[index]["metadata"].get("source"))

        # Sort only the eligible documents by BM25 score
        ranked_indices = sorted(
            candidate_indices,
            key = lambda index: scores[index],
            reverse= True
        )[:top_k]

        retrieved_chunks = []
        for index in ranked_indices:
            score = float(scores[index])
            if score <= 0:
                continue
            chunk = self.documents[index].copy()
            chunk['bm25_score'] = score
            retrieved_chunks.append(chunk)

        return retrieved_chunks
