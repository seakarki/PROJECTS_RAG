from sqlalchemy import Column, Integer,String,Text,DateTime
from sqlalchemy.sql import func
from rag.database.connection import Base

class ChatMessage(Base):
    __tablename__ ="chat_messages"
    feedback = Column(String(20), nullable=True)
    id = Column(Integer,primary_key=True,index=True)
    session_id = Column(String(100),index = True,nullable=False)
    question = Column(Text,nullable=False)
    answer = Column(Text,nullable=False)
    created_at = Column(DateTime(timezone=True),server_default=func.now())
