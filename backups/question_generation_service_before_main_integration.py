import json
import re

from app.models.schemas import (
    Question,
    QuestionCategory,
    Difficulty,
    QuestionGenerationRequest,
    QuestionGenerationResponse,
)

from app.services.ai_service import gemini_service
from app.services.resume_analysis_service import resume_analysis_service


MAX_GENERATION_ATTEMPTS = 3

CATEGORY_COUNTS = {
    QuestionCategory.CORE_TECHNICAL: 3,
    QuestionCategory.ADVANCED_TECHNICAL: 2,
    QuestionCategory.PROJECT_BASED: 2,
    QuestionCategory.SCENARIO_BASED: 2,
    QuestionCategory.JD_ALIGNMENT: 1,
}

DIFFICULTY_COUNTS = {
    Difficulty.BASIC: 3,
    Difficulty.INTERMEDIATE: 3,
    Difficulty.DIFFICULT: 4,
}


def parse_json_response(response_text: str) -> dict:
    """Convert Gemini's JSON response into a Python dictionary."""

    text = response_text.strip()

    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Gemini returned invalid JSON: {error}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Gemini response must be a JSON object.")

    return result


def normalize_text(value: str) -> str:
    """Normalize text for duplicate detection."""

    return re.sub(
        r"\s+",
        " ",
        value.strip().lower()
    )


def validate_question_distribution(questions: list[Question]) -> None:
    """Enforce the required category and difficulty distribution."""

    if len(questions) != 10:
        raise ValueError("Exactly 10 questions are required.")

    category_counts = {
        category: 0
        for category in CATEGORY_COUNTS
    }

    difficulty_counts = {
        difficulty: 0
        for difficulty in DIFFICULTY_COUNTS
    }

    for question in questions:
        category_counts[question.category] += 1
        difficulty_counts[question.difficulty] += 1

    if category_counts != CATEGORY_COUNTS:
        raise ValueError(
            f"Incorrect category distribution: {category_counts}"
        )

    if difficulty_counts != DIFFICULTY_COUNTS:
        raise ValueError(
            f"Incorrect difficulty distribution: {difficulty_counts}"
        )

    numbers = [
        question.question_number
        for question in questions
    ]

    if sorted(numbers) != list(range(1, 11)):
        raise ValueError(
            "Question numbers must be sequential from 1 to 10."
        )

    normalized_questions = [
        normalize_text(question.question)
        for question in questions
    ]

    if len(set(normalized_questions)) != 10:
        raise ValueError("Duplicate questions were detected.")


def build_generation_prompt(
    request: QuestionGenerationRequest,
    resume_data: dict,
    previous_feedback: str = "",
) -> str:

    categories = {
        "Core Technical Skills": 3,
        "Advanced Technical Knowledge": 2,
        "Real-World Project-Based": 2,
        "Scenario-Based / Problem-Solving": 2,
        "JD & Role Alignment": 1,
    }

    difficulties = {
        "Basic": 3,
        "Intermediate": 3,
        "Difficult": 4,
    }

    return f"""
You are a senior technical interviewer and interview-question designer.

Your task is to generate exactly 10 high-quality technical interview
questions using THREE inputs:

1. Candidate resume
2. Candidate's target role
3. Job description

TARGET ROLE:
{request.target_role}

JOB DESCRIPTION:
{request.job_description}

CANDIDATE RESUME:
{request.resume_text}

STRUCTURED RESUME ANALYSIS:
{json.dumps(resume_data, indent=2)}

ADDITIONAL JOB REQUIREMENTS:
Mandatory skills: {request.mandatory_skills}
Preferred skills: {request.preferred_skills}
Responsibilities: {request.responsibilities}
Minimum experience: {request.experience_min}
Maximum experience: {request.experience_max}

QUESTION DISTRIBUTION — MUST BE EXACT:

Categories:
- Core Technical Skills: 3
- Advanced Technical Knowledge: 2
- Real-World Project-Based: 2
- Scenario-Based / Problem-Solving: 2
- JD & Role Alignment: 1

Difficulty:
- Basic: 3
- Intermediate: 3
- Difficult: 4

IMPORTANT ROLE RULES:

1. The target role is the primary role for question generation.
2. Use the job description to understand responsibilities,
   technologies and expected knowledge.
3. If the JD title differs from the target role, do not
   automatically replace the target role with the JD title.
4. Keep questions relevant to the target role.
5. Do not make questions about AI, machine learning or LLMs
   unless they are relevant to the target role or JD.

RESUME ACCURACY RULES:

1. Never invent projects, technologies, experience or achievements.
2. Ask project-specific questions only about projects explicitly
   present in the resume.
3. Do not claim that a candidate used a technology unless
   the resume supports that claim.
4. Do not exaggerate project metrics or responsibilities.
5. If a skill appears in the JD but not the resume, test it as
   general technical knowledge.
6. Never describe a JD skill as the candidate's experience.
7. Keep resume_alignment factually accurate.

QUESTION QUALITY RULES:

1. Every question must be technically meaningful.
2. Questions must be specific to the target role.
3. Avoid generic questions that could apply to any profession.
4. Avoid repeating the same technical concept in different words.
5. Basic questions should test foundational knowledge.
6. Intermediate questions should test practical understanding.
7. Difficult questions should test deeper reasoning and design.
8. Scenario questions must describe a hypothetical situation.
9. Project-based questions must ask about actual resume projects.
10. Do not turn a project explanation question into a scenario question.

CATEGORY DEFINITIONS:

Core Technical Skills:
Fundamental technologies and concepts needed for the target role.

Advanced Technical Knowledge:
Deeper architecture, optimization, scalability, security
or advanced technical concepts.

Real-World Project-Based:
Questions about the candidate's actual resume projects,
implementation choices, architecture and challenges.

Scenario-Based / Problem-Solving:
Hypothetical technical incidents or situations requiring
diagnosis, troubleshooting or decision-making.

JD & Role Alignment:
A question that checks an important responsibility or skill
from the job description in relation to the target role.

OUTPUT REQUIREMENTS:

Return ONLY valid JSON in this structure:

{{
    "questions": [
        {{
            "question_number": 1,
            "question": "Question text",
            "category": "Core Technical Skills",
            "related_skill": "Relevant skill",
            "difficulty": "Basic",
            "resume_alignment": "Accurate explanation of resume relevance",
            "jd_alignment": "Accurate explanation of JD relevance",
            "options": {
                "A": "First answer option",
                "B": "Second answer option",
                "C": "Third answer option",
                "D": "Fourth answer option"
            },
            "correct_answer": "A"
        }}
    ]
}}

Generate exactly 10 questions.

MULTIPLE-CHOICE RULES — MUST FOLLOW:

1. Preserve the original question's technical intent and relevance.
2. Every question must have exactly four options: A, B, C and D.
3. Exactly ONE option must be technically correct.
4. The other three options must be plausible but incorrect.
5. Avoid silly, obviously incorrect or unrelated options.
6. Keep questions and options short, clear and readable.
7. Do not reveal the correct answer in the question text.
8. Set correct_answer to the letter of the correct option.
9. Do not generate explanations.
10. Do not change the required category or difficulty distribution.

Do not include Markdown fences.
Do not include explanations outside JSON.

PREVIOUS VALIDATION FEEDBACK:
{previous_feedback}
"""


def validate_generated_questions(data: dict) -> list[Question]:
    """Convert generated JSON into validated Pydantic questions."""

    if "questions" not in data:
        raise ValueError("Gemini response is missing the questions field.")

    if not isinstance(data["questions"], list):
        raise ValueError("The questions field must be a list.")

    questions = [
        Question.model_validate(item)
        for item in data["questions"]
    ]

    validate_question_distribution(questions)

    return questions


def build_quality_evaluation_prompt(
    request: QuestionGenerationRequest,
    resume_data: dict,
    questions: list[Question],
) -> str:

    return f"""
You are an independent senior technical interview quality auditor.

Review these 10 generated interview questions.

TARGET ROLE:
{request.target_role}

JOB DESCRIPTION:
{request.job_description}

ORIGINAL RESUME:
{request.resume_text}

STRUCTURED RESUME DATA:
{json.dumps(resume_data, indent=2)}

GENERATED QUESTIONS:
{json.dumps(
    [question.model_dump() for question in questions],
    indent=2
)}

CHECK EACH QUESTION FOR:

1. Technical correctness.
2. Relevance to the target role.
3. Relevance to the job description.
4. Accurate use of resume information.
5. Correct category classification.
6. Correct difficulty classification.
7. Uniqueness and lack of repetition.
8. Clear and understandable wording.
9. No invented projects, technologies or achievements.
10. No false claims about candidate experience.

IMPORTANT:

- A project explanation question belongs to Real-World Project-Based.
- A hypothetical incident belongs to Scenario-Based / Problem-Solving.
- A JD skill missing from the resume can still be tested as
  general knowledge.
- Do not reject a question merely because its skill is absent
  from the resume if it is relevant to the JD.
- Do not allow the JD title to override the target role.
- Check that the overall category and difficulty counts are exact.

Return ONLY valid JSON:

{{
    "approved": true,
    "issues": []
}}

If there are problems:

{{
    "approved": false,
    "issues": [
        "Question 8 is incorrectly classified."
    ]
}}

Be strict and objective.
"""


def evaluate_question_quality(
    request: QuestionGenerationRequest,
    resume_data: dict,
    questions: list[Question],
) -> dict:

    prompt = build_quality_evaluation_prompt(
        request,
        resume_data,
        questions,
    )

    response = gemini_service.generate_content(prompt)

    evaluation = parse_json_response(response)

    if not isinstance(evaluation.get("approved"), bool):
        raise ValueError(
            "Quality evaluation returned an invalid approval status."
        )

    if not isinstance(evaluation.get("issues"), list):
        raise ValueError(
            "Quality evaluation returned an invalid issues list."
        )

    return evaluation


def generate_questions(
    request: QuestionGenerationRequest,
) -> QuestionGenerationResponse:
    """
    Generate and validate personalized interview questions.
    """

    if not request.resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not request.target_role.strip():
        raise ValueError("Target role cannot be empty.")

    if not request.job_description.strip():
        raise ValueError("Job description cannot be empty.")

    # Step 1: Analyze the candidate's resume.
    resume_data = resume_analysis_service.analyze_resume(
        request.resume_text
    )

    previous_feedback = ""

    # Step 2: Generate and validate questions.
    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):

        print(
            f"Question generation attempt "
            f"{attempt}/{MAX_GENERATION_ATTEMPTS}"
        )

        try:
            generation_prompt = build_generation_prompt(
                request=request,
                resume_data=resume_data,
                previous_feedback=previous_feedback,
            )

            ai_response = gemini_service.generate_content(
                generation_prompt
            )

            generated_data = parse_json_response(ai_response)

            questions = validate_generated_questions(
                generated_data
            )

            # Step 3: Independent quality evaluation.
            evaluation = evaluate_question_quality(
                request=request,
                resume_data=resume_data,
                questions=questions,
            )

            if evaluation["approved"] is True:

                print("Question generation approved.")

                return QuestionGenerationResponse(
                    target_role=request.target_role,
                    total_questions=10,
                    questions=questions,
                )

            previous_feedback = json.dumps(
                evaluation["issues"],
                indent=2,
            )

            print(
                "Quality evaluation rejected the questions. "
                "Regenerating..."
            )

        except Exception as error:

            previous_feedback = str(error)

            print(
                f"Generation attempt {attempt} failed: {error}"
            )

    raise RuntimeError(
        "Unable to generate 10 validated and quality-approved "
        "questions after "
        f"{MAX_GENERATION_ATTEMPTS} attempts. "
        f"Last feedback: {previous_feedback}"
    )

class QuestionGenerationService:

    def generate_questions(self, request):
        return generate_questions(request)


question_generation_service = QuestionGenerationService()
