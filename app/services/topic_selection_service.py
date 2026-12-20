from typing import Any, Dict, List


QUESTION_PLAN = [
    {"category": "Fundamentals", "question_type": "Conceptual",
     "focus": "Core technical concepts and fundamental knowledge"},
    {"category": "Fundamentals", "question_type": "Conceptual",
     "focus": "Understanding of technologies and concepts in the resume"},
    {"category": "Fundamentals", "question_type": "Conceptual",
     "focus": "Fundamental knowledge demonstrated through projects"},

    {"category": "Intermediate", "question_type": "Practical",
     "focus": "Practical implementation of a resume-listed skill"},
    {"category": "Intermediate", "question_type": "Practical",
     "focus": "Technical implementation and project understanding"},
    {"category": "Intermediate", "question_type": "Practical",
     "focus": "Frameworks, tools, and technologies used in the resume"},
    {"category": "Intermediate", "question_type": "Practical",
     "focus": "Hands-on technical experience and responsibilities"},
    {"category": "Intermediate", "question_type": "Practical",
     "focus": "Practical knowledge relevant to the target role and JD"},

    {"category": "Scenario-Based", "question_type": "Scenario",
     "focus": "Solving a realistic technical problem related to candidate experience"},
    {"category": "Scenario-Based", "question_type": "Scenario",
     "focus": "Applying technical knowledge to a realistic workplace situation"},
]


EXPERIENCE_LEVEL_GUIDANCE = {
    "0-3 Years": (
        "Preserve the existing beginner-friendly approach. "
        "Use resume-based fundamentals and simple practical questions."
    ),
    "3-5 Years": (
        "Focus on practical implementation, application of concepts, "
        "everyday problem-solving, and documented responsibilities."
    ),
    "5-7 Years": (
        "Focus on practical engineering, decision-making, debugging, "
        "and realistic technical challenges supported by resume evidence."
    ),
    "7-10 Years": (
        "Focus on deeper technical reasoning, architecture, ownership, "
        "trade-offs, and complex problem-solving when supported by resume evidence."
    ),
}


class TopicSelectionService:

    def create_blueprint(
        self,
        role_analysis: Dict[str, Any],
        resume_data: Dict[str, Any] = None,
        experience_level: str = "0-3 Years",
    ) -> Dict[str, Any]:

        role_analysis = role_analysis or {}
        resume_data = resume_data or {}

        guidance = EXPERIENCE_LEVEL_GUIDANCE.get(
            experience_level,
            EXPERIENCE_LEVEL_GUIDANCE["0-3 Years"],
        )

        skill_analysis = role_analysis.get("skill_analysis", {}) or {}

        resume_skills = skill_analysis.get("resume_skills", []) or []
        jd_skill_data = skill_analysis.get("jd_skills", []) or []

        # Skill extraction returns JD skills as a dictionary.
        # Support both dictionary and list formats.
        if isinstance(jd_skill_data, dict):
            jd_skills = jd_skill_data.get("all_skills", []) or []
        else:
            jd_skills = jd_skill_data or []

        common_skills = skill_analysis.get("common_skills", []) or []

        resume_skill_pool = self._unique_items(
            resume_skills
            + resume_data.get("programming_languages", [])
            + resume_data.get("technical_skills", [])
            + resume_data.get("frameworks_and_tools", [])
        )

        preferred_skills = self._unique_items(
            common_skills + resume_skill_pool
        )

        jd_skill_pool = self._unique_items(jd_skills)

        projects = resume_data.get("projects", []) or []
        work_experience = resume_data.get("work_experience", []) or []

        questions = []

        for index, plan in enumerate(QUESTION_PLAN):

            questions.append({
                "question_number": index + 1,
                "category": plan["category"],
                "question_type": plan["question_type"],
                "difficulty": self._get_difficulty(
                    plan["category"],
                    experience_level,
                ),
                "related_skill": self._select_skill(
                    index,
                    preferred_skills,
                    jd_skill_pool,
                ),
                "question_focus": plan["focus"],
                "project_evidence": self._select_evidence(
                    projects, index
                ),
                "experience_evidence": self._select_evidence(
                    work_experience, index
                ),
                "experience_level": experience_level,
                "instruction": (
                    "Prioritize the candidate's resume. Use the target role and "
                    "job description for relevance. Never invent skills, projects, "
                    "responsibilities, or work experience."
                ),
            })

        # Reserve four existing question positions for resume-based projects.
        # This does not change the 3 + 5 + 2 category distribution.
        available_projects = [
            project for project in projects
            if isinstance(project, dict)
            and (
                project.get("project_name")
                or project.get("description")
                or project.get("technologies")
                or project.get("features")
            )
        ]

        project_question_plan = {
            2: (
                "Ask one simple Basic-level question about the purpose or "
                "main objective of a specific documented candidate project."
            ),
            3: (
                "Ask one simple question about the purpose or usage of an "
                "actual technology, framework, library, or tool used in "
                "the candidate's project."
            ),
            4: (
                "Ask one question about a second documented technology, "
                "framework, library, database, or development tool used "
                "in the candidate's project. Prefer a different technology "
                "from question 3 whenever the resume provides one."
            ),
            5: (
                "Ask one practical question about how one documented "
                "project feature was implemented. Use only supported "
                "implementation details."
            ),
        }

        if available_projects:
            for question_index, project_focus in project_question_plan.items():
                selected_project = available_projects[
                    (question_index - 2) % len(available_projects)
                ]

                questions[question_index]["project_evidence"] = selected_project
                questions[question_index]["is_project_based"] = True
                questions[question_index]["question_focus"] = project_focus
                questions[question_index]["instruction"] = (
                    "This question MUST be based on the supplied project evidence. "
                    "Use only details explicitly supported by the resume. "
                    "Do not assume the candidate implemented the entire project. "
                    "If a requested detail is unavailable, use another documented "
                    "detail from the same project. Ask only one question."
                )

        return {
            "total_questions": 10,
            "experience_level": experience_level,
            "experience_guidance": guidance,
            "question_blueprint": questions,
            "category_distribution": {
                "Fundamentals": 3,
                "Intermediate": 5,
                "Scenario-Based": 2,
            },
        }

    @staticmethod
    def _unique_items(items: List[Any]) -> List[str]:
        result = []
        seen = set()

        for item in items:
            if isinstance(item, dict):
                item = (
                    item.get("name")
                    or item.get("skill")
                    or item.get("technology")
                    or str(item)
                )

            if not isinstance(item, str):
                continue

            value = item.strip()

            if value and value.lower() not in seen:
                result.append(value)
                seen.add(value.lower())

        return result

    @staticmethod
    def _select_skill(
        index: int,
        preferred_skills: List[str],
        jd_skills: List[str],
    ) -> str:

        if preferred_skills:
            return preferred_skills[index % len(preferred_skills)]

        if jd_skills:
            return jd_skills[index % len(jd_skills)]

        return "Technical knowledge demonstrated in the resume"

    @staticmethod
    def _select_evidence(
        evidence_list: List[Any],
        index: int,
    ) -> Dict[str, Any]:

        if not evidence_list:
            return {}

        selected = evidence_list[index % len(evidence_list)]

        if isinstance(selected, dict):
            return selected

        return {"description": str(selected)}

    @staticmethod
    def _get_difficulty(
        category: str,
        experience_level: str,
    ) -> str:

        difficulty_map = {
            "0-3 Years": {
                "Fundamentals": "Basic",
                "Intermediate": "Basic",
                "Scenario-Based": "Basic",
            },
            "3-5 Years": {
                "Fundamentals": "Basic",
                "Intermediate": "Intermediate",
                "Scenario-Based": "Intermediate",
            },
            "5-7 Years": {
                "Fundamentals": "Intermediate",
                "Intermediate": "Intermediate",
                "Scenario-Based": "Intermediate",
            },
            "7-10 Years": {
                "Fundamentals": "Intermediate",
                "Intermediate": "Intermediate",
                "Scenario-Based": "Intermediate",
            },
        }

        selected = difficulty_map.get(
            experience_level,
            difficulty_map["0-3 Years"],
        )

        return selected.get(category, "Intermediate")


topic_selection_service = TopicSelectionService()
