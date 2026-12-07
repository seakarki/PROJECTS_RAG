from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker,declarative_base
from dotenv import load_dotenv
import os
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is not set. Check your .env file.")

engine = create_engine(url=DATABASE_URL,
                       pool_pre_ping=True,
                       pool_size=5,
                       pool_timeout=30,
                       max_overflow=10)
session_local = sessionmaker(
    autoflush=False,
    autocommit = False,
    bind=engine

)
Base = declarative_base(
)

def init_db():
    from rag.database.models import ChatMessage
    Base.metadata.create_all(bind=engine)

def get_db():
    db = session_local()
    try:
        yield db
    finally:
        db.close()

#brew services start postgresql@17
#sql -d rag_db
