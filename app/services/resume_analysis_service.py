import json
import re

from app.services.ai_service import gemini_service


class ResumeAnalysisService:

    def analyze_resume(self, resume_text: str) -> dict:

        prompt = f"""
You are an expert resume analyser.

Analyse the candidate's resume and extract information
accurately.

IMPORTANT RULES:

1. Extract only information explicitly supported by the resume.
2. Never invent skills, projects, education or experience.
3. Do not assume that a technology was used just because
   it is mentioned in another context.
4. If information is missing, return an empty list.
5. Preserve the original meaning of the resume.

RESUME:
{resume_text}

Return ONLY valid JSON in this structure:

{{
    "education": [],
    "technical_skills": [],
    "programming_languages": [],
    "frameworks_and_tools": [],
    "projects": [
        {{
            "project_name": "",
            "description": "",
            "technologies": []
        }}
    ],
    "work_experience": [
        {{
            "company": "",
            "role": "",
            "responsibilities": []
        }}
    ],
    "certifications": []
}}

Do not include Markdown code fences.
Do not include explanations outside JSON.
"""

        try:

            ai_response = gemini_service.generate_content(
                prompt
            )

            cleaned_response = ai_response.strip()

            cleaned_response = re.sub(
                r"^```(?:json)?\\s*|\\s*```$",
                "",
                cleaned_response,
                flags=re.IGNORECASE,
            )

            resume_data = json.loads(cleaned_response)

            if not isinstance(resume_data, dict):
                raise ValueError(
                    "Resume analysis must return a JSON object."
                )

            required_fields = [
                "education",
                "technical_skills",
                "programming_languages",
                "frameworks_and_tools",
                "projects",
                "work_experience",
                "certifications"
            ]

            for field in required_fields:

                if field not in resume_data:
                    raise ValueError(
                        f"Missing resume field: {field}"
                    )

            for field in required_fields:

                if not isinstance(resume_data[field], list):
                    raise ValueError(
                        f"Invalid format for resume field: {field}"
                    )

            return resume_data

        except Exception as error:

            raise RuntimeError(
                f"Resume analysis failed: {error}"
            ) from error


resume_analysis_service = ResumeAnalysisService()