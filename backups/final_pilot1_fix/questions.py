from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException
)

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

    try:

        if not resume.filename:
            raise HTTPException(
                status_code=400,
                detail="Resume filename is missing."
            )

        if not target_role.strip():
            raise HTTPException(
                status_code=400,
                detail="Please provide a target role."
            )

        if not job_description or len(job_description.strip()) < 20:
            raise HTTPException(
                status_code=400,
                detail="Please provide a valid job description."
            )

        file_bytes = await resume.read()

        if not file_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded resume is empty."
            )

        resume_text = resume_parser.extract_text(
            resume.filename,
            file_bytes
        )

        if not resume_text or len(resume_text.strip()) < 50:
            raise HTTPException(
                status_code=400,
                detail="Could not extract sufficient text from the resume."
            )

        request = QuestionGenerationRequest(
            resume_text=resume_text,
            target_role=target_role.strip(),
            job_description=job_description.strip()
        )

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