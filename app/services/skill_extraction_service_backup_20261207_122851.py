import json
import re

from app.services.ai_service import gemini_service


class SkillExtractionService:
    """
    Dynamically analyses resume skills, JD requirements and target role
    using Gemini. No manually maintained skill or role taxonomy.
    """

    @staticmethod
    def _parse_json(response: str) -> dict:
        response = response.strip()

        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE,
        )

        data = json.loads(response)

        if not isinstance(data, dict):
            raise ValueError("Gemini returned an invalid analysis.")

        return data

    @staticmethod
    def _clean_list(value) -> list[str]:
        if not isinstance(value, list):
            return []

        result = []
        seen = set()

        for item in value:
            if not isinstance(item, str):
                continue

            item = item.strip()

            if item and item.lower() not in seen:
                result.append(item)
                seen.add(item.lower())

        return result

    def analyze_inputs(
        self,
        resume_text: str,
        job_description: str,
        target_role: str,
        resume_data: dict | None = None,
        mandatory_skills: list[str] | None = None,
        preferred_skills: list[str] | None = None,
    ) -> dict:

        prompt = f"""
You are an expert technical recruiter and technical skills analyst.

Analyse the candidate resume, target role and job description.

TARGET ROLE:
{target_role}

JOB DESCRIPTION:
{job_description}

RESUME:
{resume_text}

STRUCTURED RESUME:
{json.dumps(resume_data or {}, ensure_ascii=False)}

ADDITIONAL MANDATORY SKILLS:
{json.dumps(mandatory_skills or [])}

ADDITIONAL PREFERRED SKILLS:
{json.dumps(preferred_skills or [])}

RULES:

1. Identify technical skills dynamically. Do not use a fixed role list.
2. Identify skills explicitly supported by the resume.
3. Identify skills required by the job description.
4. Identify the important technical competencies for the target role.
5. Separate mandatory and preferred JD skills.
6. Do not assume the candidate knows a JD skill just because it
   appears in the job description.
7. Do not invent technologies, projects or experience.
8. Understand the actual target role even if it is uncommon.
9. Keep skill names clear and consistent.
10. Return valid JSON only.

OUTPUT FORMAT:

{{
  "target_role": "{target_role}",
  "role_profile": {{
    "role_summary": "",
    "core_competencies": [],
    "advanced_competencies": [],
    "recognized": true
  }},
  "resume_skills": [],
  "jd_skills": {{
    "all_skills": [],
    "mandatory_skills": [],
    "preferred_skills": []
  }},
  "experience_evidence": [],
  "project_evidence": []
}}
"""

        response = gemini_service.generate_content(prompt)
        data = self._parse_json(response)

        role_profile = data.get("role_profile", {})
        jd_data = data.get("jd_skills", {})

        if not isinstance(role_profile, dict):
            role_profile = {}

        if not isinstance(jd_data, dict):
            jd_data = {}

        resume_skills = self._clean_list(
            data.get("resume_skills")
        )

        jd_skills = {
            "all_skills": self._clean_list(
                jd_data.get("all_skills")
            ),
            "mandatory_skills": self._clean_list(
                jd_data.get("mandatory_skills")
            ),
            "preferred_skills": self._clean_list(
                jd_data.get("preferred_skills")
            ),
        }

        resume_set = {
            skill.lower() for skill in resume_skills
        }

        jd_set = {
            skill.lower() for skill in jd_skills["all_skills"]
        }

        common = sorted(resume_set & jd_set)
        resume_only = sorted(resume_set - jd_set)
        jd_only = sorted(jd_set - resume_set)

        role_profile = {
            "role_summary": str(
                role_profile.get("role_summary", "")
            ),
            "core_competencies": self._clean_list(
                role_profile.get("core_competencies")
            ),
            "advanced_competencies": self._clean_list(
                role_profile.get("advanced_competencies")
            ),
            "recognized": bool(
                role_profile.get("recognized", True)
            ),
            # Compatibility fields for existing services.
            "core_skills": self._clean_list(
                role_profile.get("core_competencies")
            ),
            "advanced_skills": self._clean_list(
                role_profile.get("advanced_competencies")
            ),
        }

        return {
            "target_role": target_role,
            "role_profile": role_profile,
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "common_skills": common,
            "resume_only_skills": resume_only,
            "jd_only_skills": jd_only,
            "experience_evidence": (
                data.get("experience_evidence", [])
                if isinstance(data.get("experience_evidence"), list)
                else []
            ),
            "project_evidence": (
                data.get("project_evidence", [])
                if isinstance(data.get("project_evidence"), list)
                else []
            ),
        }


skill_extraction_service = SkillExtractionService()
