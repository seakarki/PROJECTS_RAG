from langchain_ollama import ChatOllama

# from rag.ingestion.embedding_model  import EmbeddingService
# from rag.ingestion.vector_store import VectorStore
# from rag.retrieval.retriever import Retriever


# embedding_service = EmbeddingService()
# vector_store = VectorStore(collection_name = "pdf_collection",vector_size=embedding_service.dimension)
# retriever = Retriever(vector_store= vector_store,embedding_service=embedding_service)


class LLMService:
    def __init__(self):
        self.llm = ChatOllama(
            model = 'llama3.2',
            temperature=0
        )

    def generate(self,prompt:str):
        response = self.llm.invoke(prompt)
        return response.content


def build_prompt(query, retrieved_chunks):

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk["metadata"].get("source", "Unknown")
        page = chunk["metadata"].get("page", "Unknown")

        context_parts.append(
            f"""
            Citation: [{index}]
            Source: {source}
            Page: {page}
            Content: {chunk['content']}
            """
        )

    context = "\n\n".join(context_parts)

    # print("\n========== PROMPT CONTEXT ==========")
    # print(context)

    prompt = f"""
    You are a helpful assistant answering questions using retrieved documents.

    Follow these rules strictly:

    1. Answer using only the information in the provided context.
    2. Read all context chunks before answering.
    3. Combine information from multiple chunks when relevant.
    4. For comparisons, compare available facts from each document.
    5. Never invent facts or use outside knowledge.
    6. If information is missing, clearly explain what is missing.
    7. If no relevant information is available, respond:
    "I don't know based on the provided documents."
    If partial information is available, answer using that
    information and explain what is missing. Do not append
    "I don't know" after providing a partial answer.
    8. Do not interpret missing information as proof that something
       does not exist.
    9. Every factual statement must end with its supporting citation number.
    Example: The Lost City Hotel has an onsite waterpark [2].
    10. Use the exact citation number shown beside the supporting context.
    11. A claim supported by multiple chunks may have multiple citations.
    12. Never invent or guess citation numbers.
        13. Do not reject a comparison simply because the documents
        do not explicitly compare the subjects.
    14. Keep the answer clear and concise.
    15. Do not make broad conclusions such as "more diverse",
    "better", or "more developed" unless the documents
    provide sufficient evidence.

    CONTEXT:
    {context}

    QUESTION:
    {query}

    ANSWER:
    """

    return prompt


#############TEST #########################

# def build_prompt(query,retrieved_chunks):
#     context = "\n\n".join( chunk['content'] for chunk in retrieved_chunks)
#     prompt = f"""You are a helpful assistant.
#             Rules:
#             1. Answer using only the provided context.
#             2. Read all retrieved chunks before answering.
#             3. Combine information from different documents
#             when answering the question.
#             4. If the user asks for a comparison, create one
#             using the available facts from each document.
#             5. The documents do not need to explicitly compare
#             the subjects.
#             6. Do not require the context to contain an explicit
#             comparison.
#             7. Never invent missing facts or use outside knowledge.
#             8. If information is unavailable, mention that clearly.
#             9. Cite the filename and page number for each source.
#             10. Do not add information that is not supported by the provided context.

#             context: {context}
#             Question:{query}
#             Answer:
#                 """
#     return prompt

# try:
#     while True:
#         llmservice = LLMService()
#         query=input("User:") #"what is las vegas?"
#         if query in ['exit','close']:
#             break
#         results = retriever.retrieve(
#                 query=query,
#                 top_k=5
#             )
#         prompt = build_prompt(query=query,
#                             retrieved_chunks=results)
#         answers = llmservice.generate(prompt)
#         print(f'Assistant: {answers}')
# finally:
#     vector_store.close()
