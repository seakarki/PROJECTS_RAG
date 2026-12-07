class QueryRewriter:
    def __init__(self,llm_service):
        self.llm_service = llm_service

    def rewrite(self,query:str):
        prompt = f"""
        You are a search query rewriting assistant.

        Rewrite the user's question into a clear,
        concise search query that will help retrieve
        relevant information from documents.

        Rules:
        - Preserve the original meaning.
        - Do not answer the question.
        - Do not add information that was not provided.
        - Return only the rewritten query.

        original quesiton: {query}
        Rewritten query:

            """
        rewritten_query = self.llm_service.generate(prompt)
        return rewritten_query.strip()



############test########################

# from rag.retrieval.llm_service import LLMService

# llmservice = LLMService()
# query_rewrite = QueryRewriter(llm_service = llmservice)
# query = "Which Dubai hotel has water rides for kids?"
# rewritten_query = query_rewrite.rewrite(query)
# print("Original query:", query)
# print("Rewritten query:", rewritten_query)
