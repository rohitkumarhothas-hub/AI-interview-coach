import json
import re
import logging
from typing import Any

from app.services.ai_service import gemini_service


logger = logging.getLogger(__name__)


class ProjectAnalysisService:
    """
    Resume-grounded project analysis service.

    Responsibilities:
    1. Analyse all documented candidate projects.
    2. Extract project-specific technologies and tools.
    3. Identify candidate contributions and responsibilities.
    4. Extract project features and implementation details.
    5. Verify extracted information against the original resume.
    6. Preserve existing resume-analysis projects if Gemini fails.

    Important:
    General resume skills must never automatically be attributed
    to a particular project.
    """

    PROJECT_FIELDS = [
        "project_name",
        "purpose",
        "description",
        "technologies",
        "features",
        "candidate_contributions",
        "implementation_details",
        "apis",
        "databases",
        "challenges",
    ]

    LIST_FIELDS = [
        "technologies",
        "features",
        "candidate_contributions",
        "implementation_details",
        "apis",
        "databases",
        "challenges",
    ]

    @staticmethod
    def _clean_text(value: Any) -> str:
        if not isinstance(value, str):
            return ""

        return value.strip()

    @staticmethod
    def _normalize_text(value: str) -> str:
        """
        Normalize whitespace and case for evidence comparison.
        """
        value = re.sub(r"\s+", " ", value or "")
        return value.strip().casefold()

    @classmethod
    def _is_supported(
        cls,
        evidence: Any,
        resume_text: str,
    ) -> bool:
        """
        Accept evidence only when the quoted text can be found
        in the original resume.

        This prevents Gemini from treating unsupported information
        as verified resume evidence.
        """
        if not isinstance(evidence, str):
            return False

        evidence = cls._normalize_text(evidence)
        resume = cls._normalize_text(resume_text)

        if not evidence or not resume:
            return False

        return evidence in resume

    @classmethod
    def _verified_scalar(
        cls,
        value: Any,
        evidence: Any,
        resume_text: str,
    ) -> str:
        """
        Verify a single extracted project field.
        """
        value = cls._clean_text(value)

        if not value:
            return ""

        if not cls._is_supported(evidence, resume_text):
            return ""

        return value

    @classmethod
    def _verified_list(
        cls,
        values: Any,
        evidence_values: Any,
        resume_text: str,
    ) -> list[str]:
        """
        Verify each extracted list item independently.

        Expected evidence format:

        [
            {
                "value": "React",
                "quote": "Built the interface using React"
            }
        ]
        """
        if not isinstance(values, list):
            return []

        if not isinstance(evidence_values, list):
            return []

        verified = []
        seen = set()

        evidence_map = {}

        for item in evidence_values:
            if not isinstance(item, dict):
                continue

            value = cls._clean_text(item.get("value"))
            quote = cls._clean_text(item.get("quote"))

            if value and quote:
                evidence_map[value.casefold()] = quote

        for item in values:
            if isinstance(item, dict):
                value = (
                    item.get("value")
                    or item.get("name")
                    or item.get("technology")
                    or item.get("description")
                    or ""
                )
            else:
                value = item

            if not isinstance(value, str):
                continue

            value = value.strip()

            if not value:
                continue

            identity = value.casefold()

            if identity in seen:
                continue

            quote = evidence_map.get(identity)

            if not cls._is_supported(quote, resume_text):
                continue

            verified.append(value)
            seen.add(identity)

        return verified

    @staticmethod
    def _parse_json(response: Any) -> dict:
        """
        Parse Gemini JSON responses safely.
        """
        if isinstance(response, dict):
            return response

        if hasattr(response, "text"):
            response = response.text

        if not isinstance(response, str):
            raise ValueError(
                "Gemini returned an unsupported project-analysis response."
            )

        response = response.strip()

        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE,
        )

        data = json.loads(response)

        if not isinstance(data, dict):
            raise ValueError(
                "Project analysis must return a JSON object."
            )

        return data

    @classmethod
    def _normalize_existing_project(
        cls,
        project: Any,
    ) -> dict | None:
        """
        Preserve projects already extracted by the existing
        resume-analysis service.

        These are fallback records, not newly Gemini-verified records.
        """
        if not isinstance(project, dict):
            return None

        normalized = {
            "project_name": cls._clean_text(
                project.get("project_name")
            ),
            "purpose": cls._clean_text(
                project.get("purpose")
            ),
            "description": cls._clean_text(
                project.get("description")
            ),
            "technologies": cls._clean_list(
                project.get("technologies")
            ),
            "features": cls._clean_list(
                project.get("features")
            ),
            "candidate_contributions": cls._clean_list(
                project.get("candidate_contributions")
            ),
            "implementation_details": cls._clean_list(
                project.get("implementation_details")
            ),
            "apis": cls._clean_list(
                project.get("apis")
            ),
            "databases": cls._clean_list(
                project.get("databases")
            ),
            "challenges": cls._clean_list(
                project.get("challenges")
            ),
            "source_evidence": cls._clean_list(
                project.get("source_evidence")
            ),
        }

        if not normalized["project_name"] and not any(
            normalized[field]
            for field in cls.PROJECT_FIELDS
            if field != "project_name"
        ):
            return None

        return normalized

    @classmethod
    def _clean_list(cls, values: Any) -> list[str]:
        if not isinstance(values, list):
            return []

        result = []
        seen = set()

        for item in values:
            if isinstance(item, dict):
                item = (
                    item.get("value")
                    or item.get("name")
                    or item.get("technology")
                    or item.get("description")
                    or ""
                )

            if not isinstance(item, str):
                continue

            item = item.strip()

            if item and item.casefold() not in seen:
                result.append(item)
                seen.add(item.casefold())

        return result

    @classmethod
    def _normalize_gemini_project(
        cls,
        project: Any,
        resume_text: str,
    ) -> dict | None:
        """
        Normalize and verify one project extracted by Gemini.

        Every field must have supporting evidence from the original
        resume before it is accepted.
        """
        if not isinstance(project, dict):
            return None

        field_evidence = project.get("field_evidence", {})

        if not isinstance(field_evidence, dict):
            field_evidence = {}

        normalized = {
            "project_name": cls._verified_scalar(
                project.get("project_name"),
                field_evidence.get("project_name"),
                resume_text,
            ),
            "purpose": cls._verified_scalar(
                project.get("purpose"),
                field_evidence.get("purpose"),
                resume_text,
            ),
            "description": cls._verified_scalar(
                project.get("description"),
                field_evidence.get("description"),
                resume_text,
            ),
        }

        for field in cls.LIST_FIELDS:
            normalized[field] = cls._verified_list(
                project.get(field),
                field_evidence.get(field),
                resume_text,
            )

        # Preserve verified resume excerpts.
        source_evidence = []

        for field_value in field_evidence.values():
            if isinstance(field_value, str):
                if cls._is_supported(field_value, resume_text):
                    source_evidence.append(field_value)

            elif isinstance(field_value, list):
                for item in field_value:
                    if not isinstance(item, dict):
                        continue

                    quote = cls._clean_text(item.get("quote"))

                    if cls._is_supported(quote, resume_text):
                        source_evidence.append(quote)

        normalized["source_evidence"] = cls._clean_list(
            source_evidence
        )

        # A project must have a supported identity or documented
        # project-specific content.
        if not normalized["project_name"] and not any(
            normalized[field]
            for field in cls.PROJECT_FIELDS
            if field != "project_name"
        ):
            return None

        if not normalized["source_evidence"]:
            return None

        return normalized

    @classmethod
    def _normalize_projects(
        cls,
        projects: Any,
        resume_text: str,
    ) -> list[dict]:
        if not isinstance(projects, list):
            return []

        result = []
        seen = set()

        for project in projects:
            normalized = cls._normalize_gemini_project(
                project,
                resume_text,
            )

            if not normalized:
                continue

            identity = (
                normalized["project_name"]
                or normalized["description"]
            ).casefold()

            if identity in seen:
                continue

            result.append(normalized)
            seen.add(identity)

        return result

    @classmethod
    def _merge_projects(
        cls,
        extracted_projects: list[dict],
        existing_projects: list[dict],
    ) -> list[dict]:
        """
        Merge Gemini's verified project analysis with existing
        resume-analysis projects.

        Verified Gemini information takes priority.
        Existing project information is retained as fallback.
        """
        merged = []
        project_map = {}

        for project in extracted_projects + existing_projects:
            if not isinstance(project, dict):
                continue

            normalized = (
                project
                if project in extracted_projects
                else cls._normalize_existing_project(project)
            )

            if not normalized:
                continue

            identity = (
                normalized.get("project_name")
                or normalized.get("description")
                or ""
            ).casefold().strip()

            if not identity:
                continue

            if identity not in project_map:
                project_map[identity] = normalized.copy()
                merged.append(project_map[identity])
                continue

            existing = project_map[identity]

            for field in cls.PROJECT_FIELDS:
                if field in cls.LIST_FIELDS:
                    combined = (
                        existing.get(field, [])
                        + normalized.get(field, [])
                    )

                    existing[field] = cls._clean_list(combined)

                elif not existing.get(field):
                    existing[field] = normalized.get(field, "")

            existing["source_evidence"] = cls._clean_list(
                existing.get("source_evidence", [])
                + normalized.get("source_evidence", [])
            )

        return merged

    @staticmethod
    def _build_prompt(
        resume_text: str,
        resume_data: dict,
    ) -> str:
        """
        Construct the detailed resume-grounded project analysis prompt.
        """
        structured_data = json.dumps(
            resume_data,
            ensure_ascii=False,
            default=str,
        )

        return f"""
You are an expert resume analyst and project evidence extraction AI.

YOUR TASK:

Carefully examine the COMPLETE original resume and identify
EVERY actual project documented by the candidate.

This is an evidence extraction task, not a generic interview
question generation task.

The extracted information will later be used by another AI
to generate personalised interview questions.

Therefore, accuracy and project-specific evidence are essential.

====================================================
ORIGINAL RESUME
====================================================

{resume_text}

====================================================
EXISTING STRUCTURED RESUME ANALYSIS
====================================================

{structured_data}

====================================================
PROJECT EXTRACTION REQUIREMENTS
====================================================

For EVERY identifiable project, extract:

1. Project name.
2. Project purpose and main objective.
3. Project description.
4. Actual technologies used in that project.
5. Frameworks used in that project.
6. Libraries used in that project.
7. Tools used in that project.
8. Actual project features.
9. Candidate's documented contributions.
10. Candidate's documented responsibilities.
11. Practical implementation details.
12. APIs, if explicitly documented.
13. Databases, if explicitly documented.
14. Challenges and solutions, if documented.

====================================================
STRICT EVIDENCE RULES
====================================================

1. The original resume is the primary source of truth.

2. Analyse the entire resume. Do not examine only the projects
   section.

3. Identify all documented personal, academic, internship and
   professional projects.

4. Do not omit a project merely because its description is short.

5. Never invent a project, feature, technology, framework,
   library, database, API, responsibility or contribution.

6. Do not assume the candidate implemented an entire project.

7. Distinguish the candidate's own responsibilities from the
   overall project description.

8. A technology listed in a general Skills or Tools section
   MUST NOT automatically be assigned to a particular project.

9. Associate a technology or tool with a project ONLY when
   the resume explicitly connects it to that project.

10. If the resume lists Figma, React, Python, Jira, Notion,
    or any other tool separately, do not assume it was used
    in every project.

11. Do not convert job responsibilities into project features
    unless the resume explicitly supports that connection.

12. Do not infer APIs, databases, architecture or implementation
    details from a project's name or target role.

13. If a detail is missing, return an empty string or empty list.

14. Do not include education, certifications or personal
    background as project information.

====================================================
MANDATORY FIELD EVIDENCE
====================================================

Every extracted field MUST have supporting evidence.

For scalar fields, provide one exact excerpt copied from the
original resume.

For list fields, provide an evidence object for EACH extracted
item, containing:

- value: the extracted information.
- quote: an exact excerpt from the original resume supporting it.

The quote must be copied from the original resume.
Do not invent or rewrite the quote.

If no supporting excerpt exists, do not extract the field.

====================================================
OUTPUT FORMAT
====================================================

Return valid JSON only.

Use this exact structure:

{{
  "projects": [
    {{
      "project_name": "",
      "purpose": "",
      "description": "",
      "technologies": [],
      "features": [],
      "candidate_contributions": [],
      "implementation_details": [],
      "apis": [],
      "databases": [],
      "challenges": [],
      "field_evidence": {{
        "project_name": "",
        "purpose": "",
        "description": "",
        "technologies": [
          {{
            "value": "",
            "quote": ""
          }}
        ],
        "features": [
          {{
            "value": "",
            "quote": ""
          }}
        ],
        "candidate_contributions": [
          {{
            "value": "",
            "quote": ""
          }}
        ],
        "implementation_details": [
          {{
            "value": "",
            "quote": ""
          }}
        ],
        "apis": [
          {{
            "value": "",
            "quote": ""
          }}
        ],
        "databases": [
          {{
            "value": "",
            "quote": ""
          }}
        ],
        "challenges": [
          {{
            "value": "",
            "quote": ""
          }}
        ]
      }}
    }}
  ]
}}

If no identifiable projects exist, return:

{{"projects": []}}

Do not include markdown fences.
Do not include explanations outside JSON.
Do not generate interview questions.
Your only task is accurate project extraction.
"""

    def analyze_projects(
        self,
        resume_text: str,
        resume_data: dict | None = None,
    ) -> dict:
        """
        Analyse all projects documented in the candidate's resume.

        Gemini's extracted fields are checked against original resume
        evidence before being accepted.

        Existing resume-analysis projects are retained if Gemini
        analysis fails or returns incomplete information.
        """
        resume_data = resume_data or {}

        if not isinstance(resume_data, dict):
            resume_data = {}

        existing_projects = []

        raw_existing = resume_data.get("projects", [])

        if isinstance(raw_existing, list):
            for project in raw_existing:
                normalized = self._normalize_existing_project(project)

                if normalized:
                    existing_projects.append(normalized)

        if not isinstance(resume_text, str) or not resume_text.strip():
            logger.warning(
                "Project analysis skipped: original resume text is empty."
            )

            return {
                "total_projects": len(existing_projects),
                "projects": existing_projects,
                "analysis_status": "fallback",
            }

        print("\nSTEP 1.5: Analysing candidate projects...")
        print("Project analysis source: Original resume")
        print("Existing projects:", len(existing_projects))

        try:
            prompt = self._build_prompt(
                resume_text=resume_text,
                resume_data=resume_data,
            )

            print("Sending complete project evidence to Gemini...")

            ai_response = gemini_service.generate_content(prompt)

            response_data = self._parse_json(ai_response)

            extracted_projects = self._normalize_projects(
                response_data.get("projects", []),
                resume_text,
            )

            merged_projects = self._merge_projects(
                extracted_projects,
                existing_projects,
            )

            print(
                "Gemini project analysis completed:",
                len(extracted_projects),
                "verified project(s) extracted.",
            )

            print(
                "Total available projects:",
                len(merged_projects),
            )

            if not extracted_projects:
                logger.warning(
                    "Gemini returned no verifiable projects. "
                    "Preserving existing resume-analysis projects."
                )

            return {
                "total_projects": len(merged_projects),
                "projects": merged_projects,
                "analysis_status": (
                    "success"
                    if extracted_projects
                    else "fallback"
                ),
            }

        except Exception as exc:
            logger.exception(
                "Project analysis failed. "
                "Preserving existing resume projects."
            )

            print(
                "WARNING: Project analysis failed:",
                str(exc),
            )

            return {
                "total_projects": len(existing_projects),
                "projects": existing_projects,
                "analysis_status": "fallback",
            }


project_analysis_service = ProjectAnalysisService()
