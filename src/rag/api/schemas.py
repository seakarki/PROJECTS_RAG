from pydantic import BaseModel, Field, field_validator

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question", "session_id")
    @classmethod
    def validate_not_empty(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Field cannot be empty")
        return value

    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "user123",
                "question": "Which Dubai hotel has a waterpark?"
            }
        }
    }


class ChatResponse(BaseModel):
    session_id: str
    question: str
    answer: str
    sources: list[dict]
    message_id: int


class FeedbackRequest(BaseModel):
    feedback: str = Field(min_length=1, max_length=20)

    @field_validator("feedback")
    @classmethod
    def validate_feedback(cls, value):
        value = value.strip().lower()

        if value not in ["good", "bad"]:
            raise ValueError("Feedback must be 'good' or 'bad'")

        return value
