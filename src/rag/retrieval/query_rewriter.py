class QueryRewriter:
    def __init__(self,llm_service):
        self.llm_service = llm_service

    def rewrite(self,query:str,chat_history:list = None):
        if chat_history is None:
            chat_history =  []

        # Prepare conversation history
        history = ""
        for turn in chat_history[-5:]:
            history += f"""
            Previous question: {turn['question']}
            Previous answer: {turn['answer']}
            """

        prompt = f"""
        You are a search query rewriting assistant.

        Your task is to rewrite the user's latest question
        into a standalone search query.

        CONVERSATION HISTORY:
        {history}

        CURRENT QUESTION:
        {query}

        Rules:
        - Preserve the user's original intent.
        - Use conversation history to understand follow-up questions.
        - Resolve references such as "it", "they", "that hotel",
          and "what about it".
        - Make the question understandable without conversation history.
        - Do not answer the question.
        - Do not invent information.
        - If the current question is already clear, preserve its meaning.
        - Return only the rewritten query.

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
