from enum import Enum
from typing import List, Literal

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


class QuestionOptions(BaseModel):
    A: str = Field(min_length=1)
    B: str = Field(min_length=1)
    C: str = Field(min_length=1)
    D: str = Field(min_length=1)


class Question(BaseModel):
    question_number: int = Field(ge=1, le=10)
    question: str = Field(min_length=10)
    category: QuestionCategory
    related_skill: str
    difficulty: Difficulty
    resume_alignment: str
    jd_alignment: str
    options: QuestionOptions
    correct_answer: Literal["A", "B", "C", "D"]


class PublicQuestion(BaseModel):
    question_number: int
    question: str
    category: QuestionCategory
    related_skill: str
    difficulty: Difficulty
    resume_alignment: str
    jd_alignment: str
    options: QuestionOptions


class QuestionGenerationRequest(BaseModel):
    resume_text: str = Field(min_length=20)
    target_role: str = Field(min_length=2)
    job_description: str = Field(min_length=20)
    jd_title: str | None = None
    mandatory_skills: List[str] = Field(default_factory=list)
    preferred_skills: List[str] = Field(default_factory=list)
    responsibilities: List[str] = Field(default_factory=list)
    experience_min: int | None = None
    experience_max: int | None = None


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


class CandidateAnswer(BaseModel):
    question_number: int = Field(ge=1, le=10)
    selected_option: Literal["A", "B", "C", "D"]


class ExamSubmissionRequest(BaseModel):
    answers: List[CandidateAnswer]

    @field_validator("answers")
    @classmethod
    def validate_answers(cls, answers):
        if len(answers) != 10:
            raise ValueError("Exactly 10 answers must be submitted.")

        numbers = [answer.question_number for answer in answers]

        if sorted(numbers) != list(range(1, 11)):
            raise ValueError(
                "Answers must be submitted for questions 1 to 10."
            )

        return answers


class ExamGenerationResponse(BaseModel):
    exam_id: str
    target_role: str
    total_questions: int
    questions: List[PublicQuestion]


class ExamResultResponse(BaseModel):
    exam_id: str
    total_questions: int
    correct_answers: int
    incorrect_answers: int
    score: int
    percentage: float
