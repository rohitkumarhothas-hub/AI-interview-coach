from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from app.models.schemas import (
    QuestionGenerationRequest,
    QuestionGenerationResponse
)

from app.services.question_generation_service import (
    question_generation_service
)

from app.utils.resume_parser import resume_parser


router = APIRouter(
    prefix="/api/v1/questions",
    tags=["AI Interview Questions"]
)


@router.post(
    "/generate",
    response_model=QuestionGenerationResponse
)
async def generate_interview_questions(
    resume: UploadFile = File(...),
    target_role: str = Form(...),
    job_description: str = Form(...)
):
    """
    Generate 10 personalised technical interview questions
    using the candidate's resume, target role and job description.
    """

    try:
        # Validate resume file
        if not resume.filename:
            raise HTTPException(
                status_code=400,
                detail="Resume filename is missing."
            )

        # Extract resume content
        file_bytes = await resume.read()

        resume_text = resume_parser.extract_text(
            resume.filename,
            file_bytes
        )

        # Prepare generation request
        request = QuestionGenerationRequest(
            resume_text=resume_text,
            target_role=target_role,
            job_description=job_description
        )

        # Generate questions using AI
        result = question_generation_service.generate_questions(
            request
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Question generation failed: {error}"
        )