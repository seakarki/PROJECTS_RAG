from fastapi import  HTTPException,APIRouter,Request, Depends
import logging
import numpy as np
from src.rag.api.schemas import ChatRequest, ChatResponse,FeedbackRequest
from rag.api.config import settings
from sqlalchemy.orm import Session
from sqlalchemy import func
from rag.database.connection import get_db
from rag.database.models import ChatMessage
from rag.api.security import verify_api_key
from rag.api.rate_limit import limiter
from src.rag.workers.tasks import ingest_documents

from celery.result import AsyncResult
from src.rag.workers.celery_app import celery_app

logging.basicConfig(level= logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1")

@router.post("/chat",
          response_model = ChatResponse,
          summary="Chat with RAG",
          description="Submit a question and receive an answer based on the ingested documents.",

          )
@limiter.limit("10/minute")
async def chat(request:Request,
               chat_request: ChatRequest,
               db:Session = Depends(get_db),
               api_key:str = Depends(verify_api_key)):
    try:
        logger.info(
                "Chat request received | session_id=%s | question=%s",
                chat_request.session_id,
                chat_request.question
        )
        rag_pipeline= request.app.state.rag_pipeline

        messages = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == chat_request.session_id)
            .order_by(ChatMessage.id.desc())
            .limit(settings.MAX_HISTORY)
            .all()
        )

        chat_history = [
            {"question": message.question, "answer": message.answer}
            for message in reversed(messages)
            ]
        logger.info(
            "Processing chat request | request_id=%s | session_id=%s",
            request.state.request_id,
            chat_request.session_id
        )

        result = rag_pipeline.run(
            query=chat_request.question,
            vector_top_k=settings.VECTOR_TOP_K,
            bm25_top_k=settings.BM25_TOP_K,
            fusion_top_k=settings.FUSION_TOP_K,
            rerank_top_n=settings.RERANK_TOP_N,
            chat_history=chat_history
            )

        logger.info(
            "Chat request completed | request_id=%s | session_id=%s",
            request.state.request_id,
            chat_request.session_id
        )


        db_message = ChatMessage(
            session_id=chat_request.session_id,
            question=chat_request.question,
            answer=result['answer']
        )

        db.add(db_message)
        db.commit()
        db.refresh(db_message)



        result["sources"] = [
        {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in source.items()
        }
        for source in result["sources"]]

        return {
                "session_id": chat_request.session_id,
            "question": chat_request.question,
            "answer": result['answer'],
            "sources":result['sources'],
            "message_id": db_message.id
        }
    except Exception as e:
        db.rollback()
        logger.exception(
                "RAG processing failed | session_id=%s",
                chat_request.session_id
        )
        raise HTTPException(
            status_code = 500,
            detail=f"An internal error occurred while processing your question."
        )


@router.get("/health")
async def health_check():
    return {'status':'healthy'}

@router.get('/ready')
async def readiness_check(request: Request):
    if not hasattr(request.app.state,'rag_pipeline'):
        raise HTTPException(status_code=503,
                            detail = 'RAG Pipeline is not ready')
    return {
        'status':'ready',
        'service':'RAG Pipeline'
    }

@router.delete("/chat/{session_id}")
@limiter.limit("5/minute")
def clear_chat(
    session_id: str,
    request: Request,
    db: Session = Depends(get_db),
    api_key: str = Depends(verify_api_key)
):
    deleted_count = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .delete()
    )

    db.commit()

    if deleted_count == 0:
        raise HTTPException(
            status_code=404,
            detail="Session not found"
        )

    return {
        "message": "Chat history cleared",
        "session_id": session_id
    }


@router.post("/chat/{message_id}/feedback")
@limiter.limit("20/minute")
def submit_feedback(
     request: Request,
    message_id: int,
    feedback_request: FeedbackRequest,
    db: Session = Depends(get_db),
    api_key:str =Depends(verify_api_key)
):
    message = db.query(ChatMessage).filter(
        ChatMessage.id == message_id
    ).first()

    if not message:
        raise HTTPException(
            status_code=404,
            detail="Chat message not found"
        )

    message.feedback = feedback_request.feedback
    db.commit()

    return {
        "message": "Feedback saved successfully",
        "message_id": message_id,
        "feedback": message.feedback
    }

@router.get("/feedback/stats")
@limiter.limit("30/minute")
def feedback_stats( request: Request,
                   db: Session = Depends(get_db),
                   api_key: str = Depends(verify_api_key)):

    total_feedback = db.query(func.count(ChatMessage.id)).filter(
        ChatMessage.feedback.isnot(None)
    ).scalar()

    good = db.query(func.count(ChatMessage.id)).filter(
        ChatMessage.feedback == "good"
    ).scalar()

    bad = db.query(func.count(ChatMessage.id)).filter(
        ChatMessage.feedback == "bad"
    ).scalar()

    positive_percentage = (
        (good / total_feedback) * 100
        if total_feedback > 0 else 0
    )

    return {
        "total_feedback": total_feedback,
        "good": good,
        "bad": bad,
        "positive_percentage": round(positive_percentage, 2)
    }

@router.post("/ingestion")
@limiter.limit("5/minute")
def start_ingestion(
    request: Request,
    api_key: str = Depends(verify_api_key)
):
    task = ingest_documents.delay()

    return {
        "message": "Document ingestion started",
        "task_id": task.id,
        "status": task.status
    }

@router.get("/ingestion/{task_id}")
@limiter.limit("30/minute")
def ingestion_status(
    request: Request,
    task_id: str,
    api_key: str = Depends(verify_api_key)
):
    task = AsyncResult(task_id, app=celery_app)

    response = {
        "task_id": task_id,
        "status": task.status
    }

    if task.successful():
        response["result"] = task.result

    elif task.failed():
        response["error"] = str(task.result)

    return response
