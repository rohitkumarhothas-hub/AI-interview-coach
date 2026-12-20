from starlette.concurrency import run_in_threadpool
from typing import Literal

import logging

from app.services.answer_evaluation_service import answer_evaluation_service

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException,
)

from app.models.schemas import (
    QuestionGenerationRequest,
    PublicQuestion,
    PublicQuestionGenerationResponse,
)

from app.services.question_generation_service import (
    question_generation_service,
)

from app.utils.resume_parser import resume_parser


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/questions",
    tags=["AI Interview Questions"],
)


@router.post(
    "/generate",
    response_model=PublicQuestionGenerationResponse,
)
async def generate_interview_questions(
    resume: UploadFile = File(...),
    target_role: str = Form(...),
    job_description: str = Form(...),
    experience_level: Literal[
        "0-3 Years",
        "3-5 Years",
        "5-7 Years",
        "7-10 Years",
    ] = Form(...),
):

    try:
        if not resume.filename:
            raise HTTPException(
                status_code=400,
                detail="Resume filename is missing.",
            )

        if not target_role or not target_role.strip():
            raise HTTPException(
                status_code=400,
                detail="Please provide a target role.",
            )

        if not job_description or len(job_description.strip()) < 20:
            raise HTTPException(
                status_code=400,
                detail="Please provide a valid job description.",
            )

        file_bytes = await resume.read()

        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded resume is empty.",
            )

        resume_text = resume_parser.extract_text(
            resume.filename,
            file_bytes,
        )

        if not resume_text or len(resume_text.strip()) < 50:
            raise HTTPException(
                status_code=400,
                detail="Could not extract sufficient text from the resume.",
            )

        request = QuestionGenerationRequest(
            resume_text=resume_text,
            target_role=target_role.strip(),
            job_description=job_description.strip(),
            experience_level=experience_level,
        )

        result = await run_in_threadpool(
            question_generation_service.generate_questions,
            request,
        )

        # Store correct answers on the backend.
        # Never expose the answer key before exam submission.
        assessment_id = answer_evaluation_service.create_assessment(
            result.questions
        )

        public_questions = [
            PublicQuestion.model_validate(
                question.model_dump(exclude={"correct_answer"})
            )
            for question in result.questions
        ]

        return PublicQuestionGenerationResponse(
            assessment_id=assessment_id,
            experience_level=result.experience_level,
            target_role=result.target_role,
            total_questions=result.total_questions,
            questions=public_questions,
        )

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        )

    except Exception:
        logger.exception("Interview question generation failed.")

        raise HTTPException(
            status_code=500,
            detail=(
                "Question generation failed. "
                "Please try again or contact the administrator."
            ),
        )



@router.post("/submit")
async def submit_assessment(payload: dict):
    try:
        assessment_id = payload.get("assessment_id")
        answers = payload.get("answers")

        if not isinstance(assessment_id, str) or not assessment_id.strip():
            raise HTTPException(
                status_code=400,
                detail="Assessment ID is required."
            )

        if not isinstance(answers, list):
            raise HTTPException(
                status_code=400,
                detail="Answers must be provided as a list."
            )

        result = answer_evaluation_service.evaluate(
            assessment_id.strip(),
            answers,
        )

        return result

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except HTTPException:
        raise

    except Exception:
        logger.exception("Assessment scoring failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to calculate assessment score."
        )
