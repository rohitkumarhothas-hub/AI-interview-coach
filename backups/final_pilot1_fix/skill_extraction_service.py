import re

from app.core.skill_taxonomy import SKILL_ALIASES, ROLE_TAXONOMY


class SkillExtractionService:

    def __init__(self):
        self.skill_aliases = SKILL_ALIASES
        self.role_taxonomy = ROLE_TAXONOMY

    @staticmethod
    def normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text.lower()).strip()

    @staticmethod
    def contains_skill(text: str, alias: str) -> bool:
        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(alias.lower())
            + r"(?![a-z0-9])"
        )
        return bool(re.search(pattern, text, re.IGNORECASE))

    def extract_skills(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []

        normalized_text = self.normalize_text(text)
        extracted_skills = []

        for canonical_skill, aliases in self.skill_aliases.items():
            for alias in aliases:
                if self.contains_skill(normalized_text, alias):
                    extracted_skills.append(canonical_skill)
                    break

        return sorted(set(extracted_skills))

    def extract_resume_skills(
        self,
        resume_text: str,
        resume_data: dict | None = None,
    ) -> list[str]:

        combined_text = resume_text or ""

        if resume_data:
            for field in [
                "technical_skills",
                "programming_languages",
                "frameworks_and_tools",
                "projects",
            ]:
                combined_text += " " + str(resume_data.get(field, []))

        return self.extract_skills(combined_text)

    def extract_jd_skills(
        self,
        job_description: str,
        mandatory_skills: list[str] | None = None,
        preferred_skills: list[str] | None = None,
    ) -> dict:

        mandatory_skills = mandatory_skills or []
        preferred_skills = preferred_skills or []

        all_jd_text = (
            (job_description or "")
            + " "
            + " ".join(mandatory_skills)
            + " "
            + " ".join(preferred_skills)
        )

        return {
            "all_skills": self.extract_skills(all_jd_text),
            "mandatory_skills": self.extract_skills(
                " ".join(mandatory_skills)
            ),
            "preferred_skills": self.extract_skills(
                " ".join(preferred_skills)
            ),
        }

    def identify_target_role(self, target_role: str) -> dict:

        normalized_role = self.normalize_text(target_role)

        for role_id, role_data in self.role_taxonomy.items():
            for alias in role_data.get("aliases", []):
                if normalized_role == self.normalize_text(alias):
                    return {
                        "role_id": role_id,
                        "core_skills": role_data["core_skills"],
                        "advanced_skills": role_data["advanced_skills"],
                        "recognized": True,
                    }

        return {
            "role_id": "general_technical",
            "core_skills": [],
            "advanced_skills": [],
            "recognized": False,
        }

    def analyze_inputs(
        self,
        resume_text: str,
        job_description: str,
        target_role: str,
        resume_data: dict | None = None,
        mandatory_skills: list[str] | None = None,
        preferred_skills: list[str] | None = None,
    ) -> dict:

        resume_skills = self.extract_resume_skills(
            resume_text, resume_data
        )

        jd_skills = self.extract_jd_skills(
            job_description,
            mandatory_skills,
            preferred_skills,
        )

        role_data = self.identify_target_role(target_role)

        common_skills = sorted(
            set(resume_skills) & set(jd_skills["all_skills"])
        )

        resume_only_skills = sorted(
            set(resume_skills) - set(jd_skills["all_skills"])
        )

        jd_only_skills = sorted(
            set(jd_skills["all_skills"]) - set(resume_skills)
        )

        return {
            "target_role": target_role,
            "role_profile": role_data,
            "resume_skills": resume_skills,
            "jd_skills": jd_skills,
            "common_skills": common_skills,
            "resume_only_skills": resume_only_skills,
            "jd_only_skills": jd_only_skills,
        }


skill_extraction_service = SkillExtractionService()
