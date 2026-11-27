import json
from pydantic import ValidationError

from app.models.schemas import (
    QuestionGenerationRequest,
    QuestionGenerationResponse
)

from app.services.ai_service import gemini_service
from app.services.resume_analysis_service import resume_analysis_service


class QuestionGenerationService:

    MAX_RETRIES = 3

    def build_prompt(
        self,
        request: QuestionGenerationRequest,
        resume_profile: dict
    ) -> str:

        return f"""
You are an expert technical interviewer and AI interview coach.

Your task is to generate exactly 10 highly personalised technical
interview questions based on the candidate's resume, target role,
and job description.

CANDIDATE RESUME:
{request.resume_text}

EXTRACTED RESUME PROFILE:
{json.dumps(resume_profile, indent=2)}

TARGET ROLE:
{request.target_role}

JOB DESCRIPTION:
{request.job_description}


IMPORTANT RESUME ACCURACY RULES:

1. Use the extracted resume profile as a reference.
2. The original resume is the primary source of truth.
3. Never claim the candidate has a skill that is not supported
   by the resume.
4. Never invent projects, technologies, responsibilities,
   achievements or experience.
5. Distinguish between skills mentioned in the JD and skills
   demonstrated in the resume.
6. If a JD skill is absent from the resume, frame a question
   around the candidate's understanding or ability to learn it.
7. Project-based questions must refer only to actual resume projects.
8. Work experience questions must refer only to actual experience.


STRICT PROJECT-LEVEL ACCURACY RULES:

1. A technology listed in the general Technical Skills section
   must not automatically be treated as a technology used
   in a specific project.

2. Mention a technology as part of a project only when the
   resume explicitly connects that technology to that project.

3. Never transfer tools, technologies, responsibilities or
   achievements from one project to another.

4. Never invent project architecture, implementation details,
   performance results or technical responsibilities.

5. Do not exaggerate the candidate's internship responsibilities
   or experience.

6. Resume alignment must describe only what the candidate's
   resume actually supports.

7. If a technology appears in the JD but its practical use is
   not demonstrated in the resume, ask about the candidate's
   theoretical understanding instead.

8. Do not assume that knowing a technology means having
   professional experience with it.

9. When discussing a project, use its actual name and
   documented implementation details.

10. If the resume does not provide enough information to
    support a project-specific question, ask about the
    documented aspects of that project instead.


CATEGORY DISTRIBUTION:

1. Core Technical Skills: 3
2. Advanced Technical Knowledge: 2
3. Real-World Project-Based: 2
4. Scenario-Based / Problem-Solving: 2
5. JD & Role Alignment: 1


DIFFICULTY DISTRIBUTION:

1. Basic: 3
2. Intermediate: 3
3. Difficult: 4


QUESTION QUALITY RULES:

1. Basic questions assess foundational understanding.
2. Intermediate questions assess practical implementation.
3. Difficult questions assess advanced knowledge and
   problem-solving.
4. Questions must be relevant to the target role.
5. Avoid generic and repetitive questions.
6. Every question must have meaningful resume and JD alignment.
7. Questions should sound like real technical interview questions.
8. Questions should encourage the candidate to explain
   technical concepts and practical decisions.
9. Avoid asking the same concept in multiple questions.
10. Do not create questions just to fill the required count.
    Every question must have a meaningful purpose.


RESUME ALIGNMENT RULES:

1. Explain exactly which resume skill, project or experience
   supports the question.
2. Do not mention unsupported project implementations.
3. Do not claim the candidate implemented something unless
   the resume explicitly supports that claim.
4. If a question tests theoretical knowledge, clearly distinguish
   it from the candidate's practical experience.


JD ALIGNMENT RULES:

1. Explain how the question relates to the target role or JD.
2. Prioritise must-have skills from the JD.
3. Consider good-to-have and additional skills where relevant.
4. Do not confuse JD requirements with candidate experience.


OUTPUT REQUIREMENTS:

Return ONLY valid JSON.

Use exactly this structure:

{{
    "target_role": "{request.target_role}",
    "total_questions": 10,
    "questions": [
        {{
            "question_number": 1,
            "question": "Question text",
            "category": "Core Technical Skills",
            "related_skill": "Python",
            "difficulty": "Basic",
            "resume_alignment": "Resume relevance",
            "jd_alignment": "Job description relevance"
        }}
    ]
}}


FINAL VALIDATION REQUIREMENTS:

Before returning the response, verify:

- Exactly 10 questions.
- Exactly 3 Basic questions.
- Exactly 3 Intermediate questions.
- Exactly 4 Difficult questions.
- Exactly 3 Core Technical Skills questions.
- Exactly 2 Advanced Technical Knowledge questions.
- Exactly 2 Real-World Project-Based questions.
- Exactly 2 Scenario-Based / Problem-Solving questions.
- Exactly 1 JD & Role Alignment question.
- Sequential question numbers from 1 to 10.
- No duplicate questions.
- No unsupported resume claims.
- No incorrect project-specific technology associations.
- No invented experience or responsibilities.
- Every question is relevant to the target role.

Do not include Markdown code fences.
Do not include explanations outside the JSON.
"""


    def validate_response(
        self,
        ai_response: str
    ) -> QuestionGenerationResponse:

        response_data = json.loads(ai_response)

        if not isinstance(response_data, dict):
            raise ValueError(
                "AI response must be a JSON object."
            )

        result = QuestionGenerationResponse.model_validate(
            response_data
        )

        if result.total_questions != 10:
            raise ValueError(
                "Exactly 10 questions are required."
            )

        expected_categories = {
            "Core Technical Skills": 3,
            "Advanced Technical Knowledge": 2,
            "Real-World Project-Based": 2,
            "Scenario-Based / Problem-Solving": 2,
            "JD & Role Alignment": 1
        }

        expected_difficulties = {
            "Basic": 3,
            "Intermediate": 3,
            "Difficult": 4
        }

        actual_categories = {}
        actual_difficulties = {}

        for question in result.questions:

            category = question.category.value
            difficulty = question.difficulty.value

            actual_categories[category] = (
                actual_categories.get(category, 0) + 1
            )

            actual_difficulties[difficulty] = (
                actual_difficulties.get(difficulty, 0) + 1
            )

        if actual_categories != expected_categories:
            raise ValueError(
                f"Incorrect category distribution. "
                f"Expected: {expected_categories}. "
                f"Received: {actual_categories}."
            )

        if actual_difficulties != expected_difficulties:
            raise ValueError(
                f"Incorrect difficulty distribution. "
                f"Expected: {expected_difficulties}. "
                f"Received: {actual_difficulties}."
            )

        return result


    def generate_questions(
        self,
        request: QuestionGenerationRequest
    ) -> QuestionGenerationResponse:

        print("Step 1: Analysing candidate resume...")

        resume_profile = resume_analysis_service.analyze_resume(
            request.resume_text
        )

        print("Step 2: Resume analysis completed.")

        print("\n========== EXTRACTED RESUME PROFILE ==========")
        print(json.dumps(resume_profile, indent=2))
        print("================================================\n")

        prompt = self.build_prompt(
            request,
            resume_profile
        )

        last_error = None
        previous_response = ""

        for attempt in range(1, self.MAX_RETRIES + 1):

            print(
                f"Gemini generation attempt "
                f"{attempt}/{self.MAX_RETRIES}"
            )

            if attempt == 1:
                current_prompt = prompt

            else:
                current_prompt = f"""
{prompt}

IMPORTANT: Your previous response failed validation.

VALIDATION ERROR:
{last_error}

PREVIOUS RESPONSE:
{previous_response}

Correct all errors and generate a completely valid JSON response.

Follow every resume accuracy and project-level accuracy rule.

Return ONLY valid JSON.
"""

            ai_response = gemini_service.generate_content(
                current_prompt
            )

            previous_response = ai_response

            try:

                result = self.validate_response(
                    ai_response
                )

                print(
                    f"Question generation successful "
                    f"on attempt {attempt}."
                )

                return result

            except (
                json.JSONDecodeError,
                ValidationError,
                ValueError
            ) as error:

                last_error = str(error)

                print(
                    f"Validation failed on attempt {attempt}: "
                    f"{last_error}"
                )

        raise RuntimeError(
            f"Question generation failed after "
            f"{self.MAX_RETRIES} attempts. "
            f"Last error: {last_error}"
        )


question_generation_service = QuestionGenerationService()