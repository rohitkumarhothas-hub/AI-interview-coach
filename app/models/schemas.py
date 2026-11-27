from enum import Enum
from typing import List

from pydantic import BaseModel, Field, field_validator


class QuestionCategory(str, Enum):
    CORE_TECHNICAL = "Core Technical Skills"
    ADVANCED_TECHNICAL = "Advanced Technical Knowledge"
    PROJECT_BASED = "Real-World Project-Based"
    SCENARIO_BASED = "Scenario-Based / Problem-Solving"
    JD_ALIGNMENT = "JD & Role Alignment"


class Difficulty(str, Enum):
    BASIC = "Basic"
    INTERMEDIATE = "Intermediate"
    DIFFICULT = "Difficult"


class Question(BaseModel):
    question_number: int = Field(ge=1, le=10)

    question: str = Field(min_length=10)

    category: QuestionCategory

    related_skill: str

    difficulty: Difficulty

    resume_alignment: str

    jd_alignment: str


class QuestionGenerationRequest(BaseModel):
    resume_text: str = Field(min_length=20)

    target_role: str = Field(min_length=2)

    job_description: str = Field(min_length=20)


class QuestionGenerationResponse(BaseModel):
    target_role: str

    total_questions: int

    questions: List[Question]

    @field_validator("questions")
    @classmethod
    def validate_questions(cls, questions):
        if len(questions) != 10:
            raise ValueError("Exactly 10 questions must be generated.")

        numbers = [q.question_number for q in questions]

        if sorted(numbers) != list(range(1, 11)):
            raise ValueError("Question numbers must be 1 to 10.")

        texts = [q.question.strip().lower() for q in questions]

        if len(set(texts)) != 10:
            raise ValueError("Duplicate questions are not allowed.")

        return questions