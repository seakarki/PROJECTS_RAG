
from langchain_ollama import ChatOllama
from openai import OpenAI, AsyncOpenAI

from ragas.llms import  llm_factory
from ragas.embeddings import embedding_factory
import os
from dotenv import load_dotenv
from rag.ingestion.embedding_model import EmbeddingService
load_dotenv()

# 1. Initialize the standard OpenAI client

client = OpenAI(api_key=os.getenv('openi_api_key'))



evaluator_llm = llm_factory(
    model="gpt-4o-mini",
    provider="openai",
    client=client
)



# Modern evaluator embeddings
embedding_client = AsyncOpenAI(api_key=os.getenv('openi_api_key'))

evaluator_embeddings = embedding_factory(
    provider="openai",
    model="text-embedding-3-small",
    client=embedding_client,
    interface="modern"
)
