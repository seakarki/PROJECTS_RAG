from langchain_huggingface import HuggingFaceEmbeddings

class EmbeddingService:
    def __init__(self):
        # self.model_name = ("sentence-transformers/all-MiniLM-L6-v2")
        # self.model_path = "./models/all-MiniLM-L6-v2"

        self.model_name = ("./models/all-MiniLM-L6-v2")
        self.embedding_model = HuggingFaceEmbeddings(model_name = self.model_name,
                                                     model_kwargs = {"device":"cpu"},
                                                     encode_kwargs = { "normalize_embeddings": True})


        # Detect embedding dimensions
        test_vector = self.embedding_model.embed_query("test")
        self.dimension = len(test_vector)
        print("Embedding dimensions:", self.dimension)

    def embedding_documents(self,text:list[str]):
        return self.embedding_model.embed_documents(text)


    def embed_query(self, query: str):
        return self.embedding_model.embed_query(query)




# if __name__ == "__main__":
#     embedding_service = EmbeddingService()
#     test_text = "Machine learning is a branch of AI."
#     vector = embedding_service.embed_query(test_text)

#     print("Vector dimensions:", len(vector))
#     print("Embedding:", vector[:10])
