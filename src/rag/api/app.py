from contextlib import asynccontextmanager
from fastapi import FastAPI, Request

from fastapi.responses import JSONResponse
from rag.api.exceptions import log_exception
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore
from rag.retrieval.retriever import Retriever
from rag.retrieval.bm25_retriever import BM25Retriever
from rag.retrieval.rrf import RRFFusion
from rag.retrieval.reranker import Reranker
from rag.retrieval.llm_service import LLMService
from rag.rag_pipeline import RAGPipeline
from src.rag.api.routes import router
from rag.api.rate_limit import limiter
import logging
from rag.api.logging_config import setup_logging
from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler
from rag.api.middleware import RequestIDMiddleware
logging.basicConfig(level = logging.INFO)
logger = logging.getLogger(__name__)

setup_logging()

logger.info("Starting RAG application")
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Application startup
    vector_store = VectorStore()
    app.state.vector_store = vector_store

    try:
        embedding_service = EmbeddingService()
        retriever = Retriever(
            vector_store=vector_store,
            embedding_service=embedding_service
        )
        bm25_retriever = BM25Retriever(
            vector_store = vector_store
        )
        bm25_retriever.build_index()

        rrf = RRFFusion(k=60)
        reranker = Reranker()
        llm_service = LLMService()
        app.state.rag_pipeline = RAGPipeline(retriever=retriever,bm25_retriever=bm25_retriever,
                                             rrf=rrf,reranker=reranker,llm_service=llm_service)
        yield
    finally:
        vector_store.client.close()
        logger.info("Shutting down RAG application")


app = FastAPI(title='RAG API',
              description="API for our RAG APPLICATION",
              lifespan=lifespan,
              version = "1.0.0",

              )

app.state.limiter =limiter
app.add_exception_handler(RateLimitExceeded,
                          _rate_limit_exceeded_handler)
app.add_middleware(RequestIDMiddleware)

@app.get("/")
async def home():
    return {
        "message": "RAG API is running successfully"
    }

@app.get("/test-error")
def test_error():
    raise RuntimeError('This is a test error')

app.include_router(router)
#uv run uvicorn src.rag.api.app:app --reload





# chat_sessions= {}
# MAX_HISTORY =10
# router = APIRouter(prefix="/api/v1")


# class ChatRequest(BaseModel):
#     session_id: str = Field(min_length=1,max_length=100)
#     question: str = Field(min_length=1,max_length=1000)
#     model_config = {
#     "json_schema_extra": {
#         "example": {
#             "session_id": "user123",
#             "question": "Which Dubai hotel has a waterpark?"
#         }
#     }
#     }
#     @field_validator("question","session_id")
#     @classmethod
#     def validate_not_empty(cls,value):
#         value = value.strip()
#         if not value :
#             raise ValueError("Field Cannot be empty")
#         return value

# class ChatResponse(BaseModel):
#     session_id: str
#     question:str
#     answer:str
#     sources:list[dict]

# @router.get("/health")
# async def health_check():
#     return {'status':'healthy'}

# @router.get('/ready')
# async def readiness_check():
#     if not hasattr(app.state,'rag_pipeline'):
#         raise HTTPException(status_code=503,
#                             detail = 'RAG Pipeline is not ready')
#     return {
#         'status':'ready',
#         'service':'RAG Pipeline'
#     }
# @router.delete("/chat/{session_id}")
# def clear_chat(session_id:str):
#     if session_id not in chat_sessions:
#         raise HTTPException(
#             status_code=404,
#             detail='session Not Found'
#         )
#     del chat_sessions[session_id]

#     return {
#         "message":"Chat history Cleared",
#         "session_id": session_id
#     }

# @router.post("/chat",
#           response_model = ChatResponse,
#           summary="Chat with RAG",
#           description="Submit a question and receive an answer based on the ingested documents.",

#           )


# async def chat(request: ChatRequest):
#     try:
#         logger.info(
#                 "Chat request received | session_id=%s | question=%s",
#                 request.session_id,
#                 request.question
#         )
#         rag_pipeline= app.state.rag_pipeline
#         chat_history=chat_sessions.get(request.session_id,[])
#         result = rag_pipeline.run(
#             query=request.question,
#             vector_top_k=10,
#             bm25_top_k=10,
#             fusion_top_k=10,
#             rerank_top_n=3,
#             chat_history=chat_history
#             )
#         logger.info(
#             "RAG processing completed | session_id=%s",
#             request.session_id
#         )
#         chat_history.append({
#             "question": request.question,
#             "answer": result['answer'],
#         })
#         chat_history = chat_history[MAX_HISTORY:]
#         chat_sessions[request.session_id] = chat_history

#         result["sources"] = [
#         {
#             key: value.item() if isinstance(value, np.generic) else value
#             for key, value in source.items()
#         }
#         for source in result["sources"]]

#         return {
#                 "session_id": request.session_id,
#             "question": request.question,
#             "answer": result['answer'],
#             "sources":result['sources']
#         }
#     except Exception as e:
#         logger.exception(
#                 "RAG processing failed | session_id=%s",
#                 request.session_id
#         )
#         raise HTTPException(
#             status_code = 500,
#             detail=f"An internal error occurred while processing your question."
#         )
