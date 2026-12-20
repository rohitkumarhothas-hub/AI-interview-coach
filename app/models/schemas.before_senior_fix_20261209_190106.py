import re
from enum import Enum
from typing import List, Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)


class QuestionCategory(str, Enum):
    FUNDAMENTALS = "Fundamentals"
    INTERMEDIATE = "Intermediate"
    SCENARIO_BASED = "Scenario-Based"


class Difficulty(str, Enum):
    BASIC = "Basic"
    INTERMEDIATE = "Intermediate"


class QuestionType(str, Enum):
    CONCEPTUAL = "Conceptual"
    PRACTICAL = "Practical"
    SCENARIO = "Scenario"


class QuestionOptions(BaseModel):
    A: str = Field(min_length=1)
    B: str = Field(min_length=1)
    C: str = Field(min_length=1)
    D: str = Field(min_length=1)

    @field_validator("A", "B", "C", "D")
    @classmethod
    def validate_option_text(cls, value):
        if not value.strip():
            raise ValueError("Answer options cannot be empty.")

        return value.strip()


class Question(BaseModel):
    question_number: int = Field(ge=1, le=10)
    question: str = Field(min_length=10)
    question_type: QuestionType
    category: QuestionCategory
    related_skill: str
    difficulty: Difficulty
    resume_alignment: str
    jd_alignment: str
    options: QuestionOptions
    correct_answer: Literal["A", "B", "C", "D"]

    @model_validator(mode="after")
    def validate_question_length(self):
        words = re.findall(
            r"\b[\w'-]+\b",
            self.question
        )

        word_count = len(words)

        # All question types must contain 10-29 words.
        minimum = 10
        maximum = 29

        if not minimum <= word_count <= maximum:
            raise ValueError(
                f"{self.question_type.value} questions must contain "
                f"{minimum}-{maximum} words. "
                f"Received {word_count} words."
            )

        actual_difficulty = getattr(
            self.difficulty, "value", self.difficulty
        )

        if actual_difficulty != "Basic":
            raise ValueError(
                "All generated questions must have Basic difficulty."
            )

        if not self.question.strip():
            raise ValueError("Question text cannot be empty.")

        return self


class PublicQuestion(BaseModel):
    question_number: int
    question: str
    question_type: QuestionType
    category: QuestionCategory
    related_skill: str
    difficulty: Difficulty
    resume_alignment: str
    jd_alignment: str
    options: QuestionOptions


class QuestionGenerationRequest(BaseModel):
    experience_level: Literal[
        "0-3 Years",
        "3-5 Years",
        "5-7 Years",
        "7-10 Years",
        "Above 10 Years",
    ]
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
    experience_level: str
    target_role: str
    total_questions: int = Field(ge=10, le=10)
    questions: List[Question]

    @field_validator("questions")
    @classmethod
    def validate_questions(cls, questions):

        if len(questions) != 10:
            raise ValueError(
                "Exactly 10 questions must be generated."
            )

        numbers = [
            question.question_number
            for question in questions
        ]

        if sorted(numbers) != list(range(1, 11)):
            raise ValueError(
                "Question numbers must be 1 to 10."
            )

        texts = [
            re.sub(
                r"\s+",
                " ",
                question.question.strip().lower()
            )
            for question in questions
        ]

        if len(set(texts)) != 10:
            raise ValueError(
                "Duplicate questions are not allowed."
            )

        return questions


class PublicQuestionGenerationResponse(BaseModel):
    experience_level: str
    target_role: str
    total_questions: int = Field(ge=10, le=10)
    questions: List[PublicQuestion]

    @field_validator("questions")
    @classmethod
    def validate_public_questions(cls, questions):
        if len(questions) != 10:
            raise ValueError("Exactly 10 questions must be returned.")

        numbers = [q.question_number for q in questions]

        if sorted(numbers) != list(range(1, 11)):
            raise ValueError("Question numbers must be 1 to 10.")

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
            raise ValueError(
                "Exactly 10 answers must be submitted."
            )

        numbers = [
            answer.question_number
            for answer in answers
        ]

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
