class TopicSelectionService:
    """
    Selects relevant technical topics for 10 interview questions.

    Prioritizes:
    1. Skills found in both resume and JD.
    2. Relevant skills found only in resume.
    3. Relevant skills found only in JD.
    4. Other JD skills.

    Never invents candidate project experience.
    """

    QUESTION_PLAN = [
        {
            "category": "Core Technical Skills",
            "difficulty": "Basic",
            "question_type": "Conceptual"
        },
        {
            "category": "Core Technical Skills",
            "difficulty": "Basic",
            "question_type": "Conceptual"
        },
        {
            "category": "Core Technical Skills",
            "difficulty": "Intermediate",
            "question_type": "Practical"
        },
        {
            "category": "Advanced Technical Knowledge",
            "difficulty": "Intermediate",
            "question_type": "Practical"
        },
        {
            "category": "Advanced Technical Knowledge",
            "difficulty": "Difficult",
            "question_type": "Scenario"
        },
        {
            "category": "Real-World Project-Based",
            "difficulty": "Intermediate",
            "question_type": "Practical"
        },
        {
            "category": "Real-World Project-Based",
            "difficulty": "Difficult",
            "question_type": "Practical"
        },
        {
            "category": "Scenario-Based / Problem-Solving",
            "difficulty": "Intermediate",
            "question_type": "Scenario"
        },
        {
            "category": "Scenario-Based / Problem-Solving",
            "difficulty": "Intermediate",
            "question_type": "Scenario"
        },
        {
            "category": "JD & Role Alignment",
            "difficulty": "Basic",
            "question_type": "Conceptual"
        },
    ]

    @staticmethod
    def unique_skills(*groups):
        """Combine skill groups without duplicates."""

        result = []

        for group in groups:
            for skill in group:
                if skill and skill not in result:
                    result.append(skill)

        return result

    @staticmethod
    def get_project_evidence(resume_data):
        """Return valid project records from resume analysis."""

        if not isinstance(resume_data, dict):
            return []

        projects = resume_data.get("projects", [])

        if not isinstance(projects, list):
            return []

        return [
            project
            for project in projects
            if isinstance(project, dict)
        ]

    def choose_skill(self, candidates, usage_count):
        """
        Select a candidate skill with the lowest previous usage.

        Preserves priority order when usage is equal.
        """

        candidates = self.unique_skills(candidates)

        if not candidates:
            return None

        return min(
            candidates,
            key=lambda skill: usage_count.get(skill, 0)
        )

    def create_blueprint(
        self,
        role_analysis,
        resume_data=None,
    ):

        skill_analysis = role_analysis["skill_analysis"]
        topic_analysis = role_analysis["topic_analysis"]
        role_profile = role_analysis["role_profile"]

        resume_skills = skill_analysis.get(
            "resume_skills", []
        )

        jd_skills = skill_analysis.get(
            "jd_skills", {}
        ).get("all_skills", [])

        role_core = role_profile.get(
            "core_skills", []
        )

        role_advanced = role_profile.get(
            "advanced_skills", []
        )

        resume_set = set(resume_skills)
        jd_set = set(jd_skills)

        core_set = set(role_core)
        advanced_set = set(role_advanced)

        role_skills = core_set | advanced_set

        # Divide skills according to their evidence.
        common_skills = resume_set & jd_set

        resume_only = resume_set - jd_set

        jd_only = jd_set - resume_set

        # Build prioritized groups.
        common_role_skills = sorted(
            common_skills & role_skills
        )

        resume_only_role_skills = sorted(
            resume_only & role_skills
        )

        jd_only_role_skills = sorted(
            jd_only & role_skills
        )

        other_jd_skills = sorted(
            jd_set - role_skills
        )

        # Separate core and advanced technical topics.
        core_candidates = self.unique_skills(
            sorted(common_skills & core_set),
            sorted(resume_only & core_set),
            sorted(jd_only & core_set),
        )

        advanced_candidates = self.unique_skills(
            sorted(common_skills & advanced_set),
            sorted(resume_only & advanced_set),
            sorted(jd_only & advanced_set),
        )

        # Project questions must use candidate resume skills.
        project_candidates = self.unique_skills(
            sorted(common_skills & role_skills),
            sorted(resume_only_role_skills),
            sorted(resume_skills),
        )

        # Scenario questions can test both demonstrated
        # skills and JD knowledge gaps.
        scenario_candidates = self.unique_skills(
            sorted(common_role_skills),
            sorted(resume_only_role_skills),
            sorted(jd_only_role_skills),
            other_jd_skills,
        )

        # JD alignment should focus on employer expectations.
        alignment_candidates = self.unique_skills(
            sorted(jd_only_role_skills),
            sorted(jd_only),
            sorted(jd_set),
        )

        projects = self.get_project_evidence(
            resume_data
        )

        usage_count = {}
        questions = []

        category_indexes = {}

        for number, plan in enumerate(
            self.QUESTION_PLAN,
            start=1,
        ):

            category = plan["category"]

            category_indexes[category] = (
                category_indexes.get(category, 0) + 1
            )

            index = category_indexes[category] - 1

            project_evidence = None

            if category == "Core Technical Skills":
                candidates = core_candidates

            elif category == "Advanced Technical Knowledge":
                candidates = advanced_candidates

            elif category == "Real-World Project-Based":

                candidates = project_candidates

                if projects:
                    project_evidence = projects[
                        index % len(projects)
                    ]

                    # Prefer technologies documented in
                    # the selected project.
                    project_technologies = (
                        project_evidence.get(
                            "technologies", []
                        )
                    )

                    if isinstance(
                        project_technologies, list
                    ):

                        documented_skills = [
                            skill
                            for skill in project_technologies
                            if skill in resume_set
                        ]

                        candidates = self.unique_skills(
                            documented_skills,
                            candidates,
                        )

            elif category == "Scenario-Based / Problem-Solving":
                candidates = scenario_candidates

            else:
                candidates = alignment_candidates

            selected_skill = self.choose_skill(
                candidates,
                usage_count,
            )

            if selected_skill:
                usage_count[selected_skill] = (
                    usage_count.get(selected_skill, 0) + 1
                )

            if category == "Real-World Project-Based":

                if project_evidence:
                    instruction = (
                        "Base the question on the supplied "
                        "resume project. Do not invent project "
                        "details or achievements."
                    )
                else:
                    instruction = (
                        "No structured project evidence was "
                        "provided. Do not assume the candidate "
                        "completed a specific project. Ask a "
                        "practical experience question without "
                        "inventing project details."
                    )

            elif selected_skill in jd_only:
                instruction = (
                    "This skill appears in the JD but not the "
                    "resume. Test general technical knowledge. "
                    "Do not claim candidate experience."
                )

            else:
                instruction = (
                    "Use the candidate's actual resume evidence "
                    "where relevant. Never invent experience."
                )

            questions.append({
                "question_number": number,
                "category": category,
                "difficulty": plan["difficulty"],
                "question_type": plan["question_type"],
                "related_skill": selected_skill,
                "project_evidence": project_evidence,
                "instruction": instruction,
            })

        return {
            "target_role": role_analysis["target_role"],
            "total_questions": len(questions),
            "question_blueprint": questions,
            "project_evidence_available": bool(projects),
            "skill_usage": usage_count,
            "skill_priorities": {
                "common_role_skills": sorted(
                    common_role_skills
                ),
                "resume_only_role_skills": sorted(
                    resume_only_role_skills
                ),
                "jd_only_role_skills": sorted(
                    jd_only_role_skills
                ),
                "other_jd_skills": other_jd_skills,
            },
        }


topic_selection_service = TopicSelectionService()
