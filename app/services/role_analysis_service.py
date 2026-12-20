from app.services.skill_extraction_service import (
    skill_extraction_service,
)


class RoleAnalysisService:
    """
    Prioritizes technical competencies dynamically identified by Gemini.
    """

    @staticmethod
    def prioritize_topics(
        role_profile: dict,
        resume_skills: list[str],
        jd_skills: dict,
    ) -> dict:

        core = role_profile.get(
            "core_competencies",
            role_profile.get("core_skills", []),
        )

        advanced = role_profile.get(
            "advanced_competencies",
            role_profile.get("advanced_skills", []),
        )

        resume = {
            item.lower(): item for item in resume_skills
        }

        jd_all = jd_skills.get("all_skills", [])
        jd_mandatory = jd_skills.get("mandatory_skills", [])
        jd_preferred = jd_skills.get("preferred_skills", [])

        jd = {item.lower(): item for item in jd_all}
        mandatory = {
            item.lower(): item for item in jd_mandatory
        }
        preferred = {
            item.lower(): item for item in jd_preferred
        }

        overlap = sorted(
            resume[key]
            for key in resume.keys() & jd.keys()
        )

        resume_only = sorted(
            resume[key]
            for key in resume.keys() - jd.keys()
        )

        jd_only = sorted(
            jd[key]
            for key in jd.keys() - resume.keys()
        )

        return {
            "role_core_skills_in_jd": core,
            "role_advanced_skills_in_jd": advanced,
            "resume_and_jd_overlap": overlap,
            "role_relevant_jd_only": jd_only,
            "role_relevant_resume_only": resume_only,
            "other_jd_skills": [],
            "mandatory_skills": sorted(mandatory.values()),
            "preferred_skills": sorted(preferred.values()),
            "high_priority_topics": sorted(
                set(overlap + list(mandatory.values()))
            ),
            "medium_priority_topics": resume_only,
        }

    def analyze(
        self,
        resume_text: str,
        job_description: str,
        target_role: str,
        resume_data: dict | None = None,
        mandatory_skills: list[str] | None = None,
        preferred_skills: list[str] | None = None,
    ) -> dict:

        skill_analysis = skill_extraction_service.analyze_inputs(
            resume_text=resume_text,
            job_description=job_description,
            target_role=target_role,
            resume_data=resume_data,
            mandatory_skills=mandatory_skills,
            preferred_skills=preferred_skills,
        )

        role_profile = skill_analysis["role_profile"]

        topic_analysis = self.prioritize_topics(
            role_profile=role_profile,
            resume_skills=skill_analysis["resume_skills"],
            jd_skills=skill_analysis["jd_skills"],
        )

        return {
            "target_role": target_role,
            "role_profile": role_profile,
            "skill_analysis": skill_analysis,
            "topic_analysis": topic_analysis,
        }


role_analysis_service = RoleAnalysisService()
