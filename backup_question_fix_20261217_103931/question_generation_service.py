import json
import re
from pathlib import Path
from collections import Counter

from app.models.schemas import (
    Question,
    QuestionCategory,
    Difficulty,
    QuestionType,
    QuestionGenerationRequest,
    QuestionGenerationResponse,
)

from app.services.ai_service import gemini_service
from app.services.resume_analysis_service import resume_analysis_service
from app.services.project_analysis_service import project_analysis_service
from app.services.role_analysis_service import role_analysis_service
from app.services.topic_selection_service import topic_selection_service


MAX_GENERATION_ATTEMPTS = 3

CATEGORY_COUNTS = {
    QuestionCategory.FUNDAMENTALS: 3,
    QuestionCategory.INTERMEDIATE: 5,
    QuestionCategory.SCENARIO_BASED: 2,
}

# Question difficulty is determined dynamically by experience level.
# It must not use a fixed distribution across all candidates.

QUESTION_TYPE_COUNTS = {
    QuestionType.CONCEPTUAL: 3,
    QuestionType.PRACTICAL: 5,
    QuestionType.SCENARIO: 2,
}


def parse_json_response(response_text: str) -> dict:
    """Parse Gemini JSON output safely."""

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

    return re.sub(r"\s+", " ", value.strip().lower())


def validate_question_distribution(
    questions: list[Question],
    blueprint: list[dict] | None = None,
) -> None:
    """Validate all assessment distributions and blueprint alignment."""

    if len(questions) != 10:
        raise ValueError("Exactly 10 questions are required.")

    category_counts = Counter(
        question.category for question in questions
    )

    question_type_counts = Counter(
        question.question_type for question in questions
    )

    if category_counts != CATEGORY_COUNTS:
        raise ValueError(
            f"Incorrect category distribution: {category_counts}"
        )

    if question_type_counts != QUESTION_TYPE_COUNTS:
        raise ValueError(
            f"Incorrect question type distribution: {question_type_counts}"
        )

    numbers = [
        question.question_number for question in questions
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

    answer_positions = Counter(
        str(question.correct_answer).upper()
        for question in questions
    )

    required_positions = {"A", "B", "C", "D"}

    if set(answer_positions) != required_positions:
        raise ValueError(
            "Correct answers must use all four positions: A, B, C and D."
        )

    if max(answer_positions.values()) > 4:
        raise ValueError(
            "Correct answers are too heavily concentrated in one position."
        )

    if blueprint:
        for question, planned in zip(
            sorted(questions, key=lambda item: item.question_number),
            blueprint,
        ):
            if question.category.value != planned["category"]:
                raise ValueError(
                    f"Question {question.question_number} does not "
                    "match its planned category."
                )

            if question.difficulty.value != planned["difficulty"]:
                raise ValueError(
                    f"Question {question.question_number} does not "
                    "match its planned difficulty."
                )

            if question.question_type.value != planned["question_type"]:
                raise ValueError(
                    f"Question {question.question_number} does not "
                    "match its planned question type."
                )




def load_experience_prompt(experience_level: str) -> str:
    """Load the master question-generation prompt."""

    supported_levels = {
        "0-3 Years",
        "3-5 Years",
        "5-7 Years",
        "7-10 Years",
    }

    if experience_level not in supported_levels:
        raise ValueError(
            f"Unsupported experience level: {experience_level}"
        )

    prompt_path = (
        Path(__file__).resolve().parents[1]
        / "prompts"
        / "question_generation_prompt.txt"
    )

    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"Master question-generation prompt not found: {prompt_path}"
        )

    return prompt_path.read_text(encoding="utf-8")


def get_question_word_limits(experience_level: str) -> tuple[int, int]:
    """Return the approved word-count range for the selected experience."""

    limits = {
        "0-3 Years": (10, 20),
        "3-5 Years": (15, 25),
        "5-7 Years": (20, 30),
        "7-10 Years": (25, 35),
    }

    if experience_level not in limits:
        raise ValueError(
            f"Unsupported experience level: {experience_level}"
        )

    return limits[experience_level]


def get_experience_difficulty(experience_level: str) -> tuple[str, str]:
    """Return the approved experience-level difficulty and authoritative guidance."""

    level = " ".join(str(experience_level).strip().lower().split())

    difficulty_map = {
        "0-3 years": {
            "fallback": "Basic",
            "categories": {
                "Fundamentals": "Basic",
                "Intermediate": "Basic",
                "Scenario-Based": "Basic",
            },
            "words": "10-35",
            "guidance": "Beginner-friendly fundamentals, practical basics and simple workplace scenarios.",
        },
        "3-5 years": {
            "fallback": "Intermediate",
            "categories": {
                "Fundamentals": "Basic",
                "Intermediate": "Intermediate",
                "Scenario-Based": "Intermediate",
            },
            "words": "10-35",
            "guidance": "Practical implementation, debugging, application of concepts and realistic workplace problem-solving.",
        },
        "5-7 years": {
            "fallback": "Intermediate",
            "categories": {
                "Fundamentals": "Intermediate",
                "Intermediate": "Intermediate",
                "Scenario-Based": "Intermediate",
            },
            "words": "10-35",
            "guidance": "Practical engineering, technical decisions, debugging, performance and real-world challenges.",
        },
        "7-10 years": {
            "fallback": "Intermediate",
            "categories": {
                "Fundamentals": "Intermediate",
                "Intermediate": "Intermediate",
                "Scenario-Based": "Intermediate",
            },
            "words": "10-35",
            "guidance": "Practical intermediate-level questions involving technical decisions, implementation, debugging and realistic workplace challenges, supported by documented resume experience.",
        },
    }

    if level not in difficulty_map:
        raise ValueError(f"Unsupported experience level: {experience_level}")

    selected = difficulty_map[level]
    category_rules = "\n".join(
        f"- {category}: {difficulty}"
        for category, difficulty in selected["categories"].items()
    )

    guidance = (
        f"AUTHORITATIVE EXPERIENCE LEVEL: {experience_level}\n"
        f"QUESTION WORD COUNT: {selected['words']} words for EVERY question.\n"
        f"EXACT CATEGORY DIFFICULTY:\n{category_rules}\n"
        f"QUESTION FOCUS: {selected['guidance']}\n"
        "The blueprint difficulty is authoritative. Preserve it exactly. "
        "Use only Basic or Intermediate difficulty. Never generate Difficult questions. "
        "Resume evidence is primary; role and JD are supporting context. "
        "Never invent experience."
    )

    return selected["fallback"], guidance

def is_single_focus_question(question_text: str) -> bool:
    """
    Structural validation for one clear interview question.

    Avoid rejecting valid questions merely because they contain
    multiple interrogative words, such as what/when or how/why.
    """

    if not isinstance(question_text, str) or not question_text.strip():
        return False

    text = question_text.strip()

    # Reject multiple explicitly written questions.
    if text.count("?") != 1:
        return False

    action_verbs = (
        r"explain|describe|compare|list|discuss|identify|"
        r"implement|design|optimize|analyse|analyze|debug|"
        r"configure|write|create|build|test|validate|"
        r"secure|monitor|evaluate|prioritize|prioritise"
    )

    # Reject clearly combined independent requests.
    multiple_actions = re.search(
        rf"\b(?:{action_verbs})\b"
        rf".{{0,100}}\b(?:and then|also|as well as)\b"
        rf".{{0,100}}\b(?:{action_verbs})\b",
        text,
        re.IGNORECASE
    )

    if multiple_actions:
        return False

    # Reject two separately introduced interrogative clauses.
    multiple_interrogatives = re.search(
        r"\b(?:and|then)\s+"
        r"(?:what|why|how|when|where|which|who)\b",
        text,
        re.IGNORECASE
    )

    if multiple_interrogatives:
        return False

    return True



def apply_experience_difficulty(
    blueprint: dict,
    experience_level: str,
) -> dict:
    """Apply category-specific difficulty without flattening the blueprint."""

    level = " ".join(str(experience_level).strip().lower().split())

    category_map = {
        "0-3 years": {
            "Fundamentals": "Basic",
            "Intermediate": "Basic",
            "Scenario-Based": "Basic",
        },
        "3-5 years": {
            "Fundamentals": "Basic",
            "Intermediate": "Intermediate",
            "Scenario-Based": "Intermediate",
        },
        "5-7 years": {
            "Fundamentals": "Intermediate",
            "Intermediate": "Intermediate",
            "Scenario-Based": "Intermediate",
        },
        "7-10 years": {
            "Fundamentals": "Intermediate",
            "Intermediate": "Intermediate",
            "Scenario-Based": "Intermediate",
        },
    }

    if level not in category_map:
        raise ValueError(f"Unsupported experience level: {experience_level}")

    items = blueprint.get("question_blueprint", [])

    if len(items) != 10:
        raise ValueError(
            f"Expected exactly 10 blueprint entries; received {len(items)}."
        )

    selected = category_map[level]
    counts = {
        "Fundamentals": 0,
        "Intermediate": 0,
        "Scenario-Based": 0,
    }

    for index, item in enumerate(items, start=1):
        category = item.get("category") or item.get("planned_category")

        if category not in selected:
            raise ValueError(
                f"Blueprint entry {index} has invalid/missing category: {category!r}"
            )

        item["difficulty"] = selected[category]
        counts[category] += 1

    expected = {
        "Fundamentals": 3,
        "Intermediate": 5,
        "Scenario-Based": 2,
    }

    if counts != expected:
        raise ValueError(
            f"Incorrect blueprint category distribution: {counts}; expected {expected}"
        )

    _, guidance = get_experience_difficulty(experience_level)
    blueprint["experience_guidance"] = guidance

    print(
        f"SUCCESS: {experience_level} difficulty applied: "
        f"{ {category: selected[category] for category in selected} }"
    )

    return blueprint

def build_generation_prompt(
    request: QuestionGenerationRequest,
    resume_data: dict,
    role_analysis: dict,
    blueprint: dict,
    previous_feedback: str = "",
) -> str:
    """
    Generate exactly 10 simple, industry-aligned,
    resume-first interview MCQs.
    """

    difficulty, experience_guidance = get_experience_difficulty(
        request.experience_level
    )

    blueprint_questions = blueprint["question_blueprint"]

    project_based_count = sum(
        1 for item in blueprint_questions
        if item.get("is_project_based") is True
        and item.get("project_evidence")
    )

    return f"""
STRICT SCENARIO-BASED QUESTION RULES — HIGHEST PRIORITY:

1. Generate exactly 2 Scenario-Based questions.
2. Select difficulty according to the candidate's experience level.
3. For 0-3 Years, both Scenario-Based questions must be Basic.
4. For 3-5 Years, both Scenario-Based questions must be Intermediate.
5. Scenario-Based difficulty must follow the selected experience-level mapping exactly.
6. Follow the exact word-count range for the selected experience level.
7. Create realistic, resume-relevant situations appropriate to the candidate's experience.
8. Ask exactly ONE clear question in each scenario.
9. Test one primary technical competency per question.
10. Use practical problem-solving appropriate to the selected experience level.
11. Do not invent projects, responsibilities, technologies, or ownership.
12. Avoid unrelated advanced theory and competitive-programming questions.

EXPERIENCE-LEVEL GUIDANCE:

- 0-3 Years: Use very basic, everyday situations.
- 3-5 Years: Use simple practical workplace situations.
- 5-7 Years: Use simple situations related to actual candidate experience.
- 7-10 Years: Include architecture, ownership, scalability, trade-offs and complex engineering decisions when supported by the resume.

GOOD EXAMPLES:
- A user cannot log in to your app. What should you do?
- Your team misses a deadline. What should you do first?
- Users find a feature confusing. What would you do?
- A customer reports a problem. How would you respond?

BAD EXAMPLES:
- Your engineering team reports a delay that may affect the product
  launch. How would you coordinate teams and manage expectations?
- Multiple users report onboarding issues before a release. How would
  you investigate, prioritize fixes, and communicate with stakeholders?

FINAL SCENARIO VALIDATION — MANDATORY:

Before returning the final JSON:
- Check both Scenario-Based questions.
- Each must ask one clear, single-focus question within the selected experience-level word range.
- Each must follow the exact word-count range for the selected experience level.
- Each must match the selected experience level and its assigned difficulty.
- Rewrite any lengthy, complicated, or multi-part scenario.
- Both questions must use the difficulty assigned by the experience-level mapping.
- Preserve the required 3 Fundamentals + 5 Intermediate + 2
  Scenario-Based distribution.
- Preserve the existing JSON response structure.

These rules must follow the selected experience-level word range and complexity. Do not force beginner-level scenarios on experienced candidates.


ROLE:

You are an experienced Indian IT technical interviewer and
professional interview-question designer.

Your responsibility is to identify whether a candidate has
practical job-ready technical knowledge.

You are NOT a competitive programming examiner.
You are NOT conducting an advanced university examination.

Your questions must reflect realistic Indian IT company
interviews for the candidate's experience level.

====================================================
CANDIDATE INFORMATION
====================================================

TARGET ROLE:
{request.target_role}

EXPERIENCE:
{request.experience_level}

JOB DESCRIPTION:
{request.job_description}

CANDIDATE RESUME:
{request.resume_text}

STRUCTURED RESUME ANALYSIS:
{json.dumps(resume_data, ensure_ascii=False, indent=2)}

ROLE AND SKILL ANALYSIS:
{json.dumps(role_analysis, ensure_ascii=False, indent=2)}

EXPERIENCE GUIDANCE:
{experience_guidance}

====================================================
MANDATORY QUESTION BLUEPRINT
====================================================

{json.dumps(blueprint_questions, ensure_ascii=False, indent=2)}

Generate questions according to all 10 blueprint entries.

Preserve:
- question_number
- category
- difficulty
- question_type
- related_skill
- question_focus
- project_evidence
- experience_evidence

Do not reorder the blueprint.

====================================================
PROJECT-BASED QUESTION REQUIREMENTS — MANDATORY
====================================================

Number of project-based questions planned:
{project_based_count}

IMPORTANT RULES:

1. Every blueprint entry marked is_project_based = true MUST generate
   a question directly based on its supplied project_evidence.

2. Do not replace a project-based question with a generic question
   about the target role or job description.

3. Use the candidate's actual project name, purpose, technologies,
   features, implementation details, and candidate contributions
   wherever those details are available.

4. Each project-based question must test only ONE specific detail
   or competency from the supplied project evidence.

5. Do not ask the candidate to explain the entire project.

6. Do not assume that the candidate personally implemented every
   project feature or technology.

7. Ask about candidate contributions only when the resume explicitly
   supports those contributions.

8. Do not invent APIs, databases, technologies, features, challenges,
   architecture, responsibilities, or implementation details.

9. If a particular project detail is unavailable, select another
   supported detail from the same project.

10. Match every project-based question to the difficulty and word-count
    range assigned in its blueprint for the selected experience level.

11. Experience level must adjust technical depth appropriately, while
    never introducing unsupported project details or responsibilities.

12. Preserve the original question number, category, question type,
    related skill, and required question distribution.

13. When project evidence exists, generate all planned project-based
    questions from that evidence. Do not reduce their number.

14. When project evidence does not exist, do not invent projects.
    Use supported resume skills and work experience instead.

15. Follow the project question allocation specified in the blueprint:
    - One question about the project's purpose.
    - One question about an actual technology, framework, library,
      database, or development tool used in the project.
    - One question about another documented technology or tool.
    - One question about practical implementation of a documented feature.

16. At least TWO project-based questions MUST specifically test
    technologies or tools when the resume provides at least two
    distinct documented technologies or tools.

17. Prefer two different documented technologies or tools.
    Ask what a technology is used for or how it supports the project.

18. Never invent a second technology or tool just to satisfy the
    technology-question requirement. If only one is documented,
    use that technology and another supported project detail.

19. Keep every project question focused on one concept.
    Do not combine multiple technologies into one question.

20. Preserve the existing difficulty, category, question type,
    question count, and all other generation requirements.

The project analysis and candidate resume are the primary evidence.
The target role and JD are supporting context only.

====================================================
EXACT QUESTION DISTRIBUTION
====================================================

Exactly 10 questions.

1. Fundamentals: 3 questions.
2. Intermediate: 5 questions.
3. Scenario-Based: 2 questions.

Question types:

1. Conceptual: 3 questions.
2. Practical: 5 questions.
3. Scenario: 2 questions.

Use only these categories:

Fundamentals
Intermediate
Scenario-Based

Use only these question types:

Conceptual
Practical
Scenario

Allowed difficulty values:

Basic
Intermediate
Difficult

The blueprint determines the assigned category and question type.

The experience-level guidance determines actual complexity.

====================================================
STRICT EXPERIENCE DIFFICULTY
====================================================

SELECTED EXPERIENCE: {request.experience_level}

{experience_guidance}

IMPORTANT:

The difficulty must never exceed the candidate's selected
experience-level expectations.

0-3 YEARS:
- Very basic technical questions.
- Simple definitions.
- Basic technology understanding.
- Simple project knowledge.
- Basic practical examples.

3-5 YEARS:
- Basic technical questions.
- Common implementation knowledge.
- Simple API, database and programming concepts.
- Basic project-related questions.

5-7 YEARS:
- Slightly intermediate questions.
- Practical implementation knowledge.
- Common debugging situations.
- Questions about actual project decisions.
- Straightforward technical problem-solving.

7-10 YEARS:
- Use Intermediate difficulty across all three categories, with senior-level technical depth.
- Senior-level architecture, scalability, reliability and system design.
- Technical leadership, ownership and strategic decision-making when supported by the resume.
- Complex real-world scenarios and engineering trade-offs.

Use senior-level technical depth for candidates above 7 years, while avoiding unsupported resume claims and competitive-programming questions.

Fundamentals, Intermediate and Scenario-Based are category labels. Difficulty is assigned independently by experience level.

====================================================
ABSOLUTE SINGLE-QUESTION RULE
====================================================

THIS IS ONE OF THE MOST IMPORTANT REQUIREMENTS.

Every generated question must ask exactly ONE thing.

Every question must test one primary technical concept,
one competency or one practical decision.

Never combine two, three or four questions into one sentence.

BAD:
"Explain JWT authentication and authorization and describe
how you implemented both in your project."

GOOD:
"What is the purpose of JWT authentication?"

BAD:
"Explain Python decorators, generators and iterators."

GOOD:
"What is a Python decorator?"

BAD:
"How did you create your API, connect the database
and handle authentication?"

GOOD:
"How did you connect your FastAPI application to the database?"

BAD:
"What is React and how does its virtual DOM work?"

GOOD:
"What is the virtual DOM in React?"

Additional rules:

- Exactly one question mark per question.
- Never use multiple interrogative clauses.
- Do not ask candidates to explain multiple technologies.
- Do not use "and" to combine independent technical tasks.
- Do not ask candidates to compare several technologies
  unless one simple comparison is explicitly the blueprint focus.
- Never request multiple implementations in one question.
- Never ask candidates to explain an entire project in one question.

A question may contain background information, but it must
finish with only ONE clear question.

====================================================
WORD COUNT AND READABILITY
====================================================

Use these exact limits for EVERY question type.

ALL QUESTIONS:
Minimum 10 words.
Use the exact word-count range assigned to the selected experience level.
Do not use a fixed preferred word count; follow the selected experience-level range.

CONCEPTUAL:
the exact word-count range assigned to the selected experience level.

PRACTICAL:
the exact word-count range assigned to the selected experience level.

SCENARIO:
the exact word-count range assigned to the selected experience level.
Use one realistic situation appropriate to the selected experience level and ask only one clear question.
Match the scenario complexity to the selected experience level while keeping one clear primary competency.

Apply the selected experience-level word-count range separately to every question, regardless of its category or question type.

The word limit is not permission to make questions complicated.
Use simple English and avoid unnecessary technical filler.

Count using:

\\b[\\w'-]+\\b

IMPORTANT:

The word limit is not permission to make questions complicated.

Use clear, natural English. Match technical depth and sentence structure to the selected experience level.

Do not add technical filler merely to increase word count.

Conceptual and Practical questions must remain clear and readable.

Scenario-Based questions must contain one focused question,
within the exact word-count range assigned to the selected experience level. Keep the wording clear and concise.
Never generate a long scenario, case study, or multi-part question.

====================================================
SCENARIO-BASED QUESTIONS
====================================================

Both scenario questions must remain suitable for the
candidate's selected experience level.

A scenario is a simple workplace situation.

It must not become a complex system-design examination.

For example:

GOOD:

"Suppose your FastAPI application returns an error when
a user tries to log in. What would you check first to
identify the problem?"

BAD:

"Your application has authentication failures, database
connection issues and API response delays. Explain how
you would redesign the authentication system, optimize
database performance and improve the architecture."

Each scenario must:
- Describe one realistic situation.
- Use one primary technology or competency.
- Ask one clear question.
- Have one straightforward expected answer.
- Match the candidate's experience level.

Do not make scenario questions harder than the other
questions simply because they are scenarios.

====================================================
RESUME, ROLE AND JD PERSONALIZATION
====================================================

Use all three information sources intelligently.

SOURCE PRIORITY:

1. Resume: Primary evidence.
2. Target Role: Role and technology relevance.
3. JD: Supporting technical requirements.

RESUME RULES:

- Identify actual programming languages.
- Identify actual frameworks.
- Identify actual projects.
- Identify internships and work experience.
- Identify technologies the candidate has genuinely used.
- Ask about actual project implementation only when
  supported by resume evidence.
- Never invent project contributions.

TARGET ROLE RULES:

Ask simple technical questions about technologies
and competencies expected for the selected role.

JD RULES:

Use technologies, tools and responsibilities from the JD.

A technology appearing only in the JD may be tested as
general technical knowledge.

However, never claim that the candidate implemented
or used that technology professionally.

PROJECT RULES:

- Ask what the candidate actually built.
- Ask about one implementation decision at a time.
- Ask about one technology at a time.
- Ask about one simple challenge at a time.
- Academic projects and internships are valid evidence.
- Never assume ownership of an entire project.

If the resume does not provide sufficient project evidence,
use a simple role-relevant technical question instead.

Do not generate unrelated AI/ML questions unless supported
by the resume or relevant to the target role and JD.

====================================================
INDIAN IT INDUSTRY ALIGNMENT
====================================================

Questions should resemble realistic interviews at Indian
IT services companies, startups and product companies.

Prioritize:

- Programming fundamentals.
- Common framework usage.
- Database basics.
- REST API knowledge.
- Basic frontend/backend concepts.
- Project understanding.
- Common development tasks.
- Basic troubleshooting.
- Actual responsibilities.
- Practical technology usage.

Do not generate:

- LeetCode-style questions.
- Competitive programming.
- Complex dynamic programming.
- Advanced graph algorithms.
- Difficult mathematical puzzles.
- Complex system design.
- Advanced distributed-systems theory.
- Deep algorithm optimization.
- Unnecessarily difficult architecture questions.
- Questions unrelated to the selected role.

Do not use difficulty as a measure of candidate worth.

Our objective is to identify job-ready potential.

====================================================
MULTIPLE-CHOICE RULES
====================================================

Every question must have exactly four options:

A
B
C
D

Exactly ONE option must be technically correct.

The other three options must be plausible but incorrect.

Options must:

- Be short and clear.
- Use simple English.
- Be technically meaningful.
- Avoid silly distractors.
- Avoid ambiguous alternatives.
- Avoid multiple correct answers.

correct_answer must contain only:

A, B, C or D.

Do not include explanations or additional answer fields.

Vary correct answer positions.

Use all four positions at least once.

Never place more than four correct answers in one position.

====================================================
OUTPUT JSON
====================================================

Return ONLY valid JSON.

Use exactly this structure:

{{
  "questions": [
    {{
      "question_number": 1,
      "question": "Question text",
      "question_type": "Conceptual",
      "category": "Fundamentals",
      "related_skill": "Python",
      "difficulty": "Use the exact difficulty assigned in the blueprint",
      "resume_alignment": "Accurate resume relevance",
      "jd_alignment": "Accurate JD relevance",
      "options": {{
        "A": "First option",
        "B": "Second option",
        "C": "Third option",
        "D": "Fourth option"
      }},
      "correct_answer": "A"
    }}
  ]
}}

Return exactly 10 questions.

Do not add explanations, introductory text, Markdown
or additional fields.

Keep existing JSON field names unchanged.

====================================================
FINAL SELF-VALIDATION
====================================================

Before returning the JSON, verify:

1. Exactly 10 questions.
2. Exactly 3 Fundamentals.
3. Exactly 5 Intermediate.
4. Exactly 2 Scenario-Based.
5. Exactly 3 Conceptual.
6. Exactly 5 Practical.
7. Exactly 2 Scenario.
8. Correct experience-based difficulty.
9. Correct word count for every question.
10. Exactly one question per question.
11. Exactly one primary technical competency per question.
12. Exactly four options per question.
13. Exactly one correct answer per question.
14. No duplicate questions.
15. No invented project experience.
16. Resume relevance.
17. Target-role relevance.
18. JD relevance.
19. Simple and understandable English.
20. No competitive-programming questions.
21. No unnecessarily advanced questions.
22. Scenario questions must match the selected experience level and assigned difficulty.

If any question violates these rules, rewrite it before
returning the JSON.

PREVIOUS VALIDATION FEEDBACK:

{previous_feedback}

============================================================
AUTHORITATIVE FINAL EXPERIENCE-LEVEL RULES:

Follow the selected experience prompt and the mandatory blueprint.
Preserve each blueprint entry's category-specific difficulty.
Use the selected experience-level word-count range for every question.
For 7-10 Years, preserve the blueprint's Intermediate difficulty while testing senior-level architecture, ownership, strategic decisions, trade-offs, and complex problem-solving.
Do not flatten all questions to Basic.
Resume evidence remains the primary source of truth.


============================================================

"""




def repair_question_lengths(
    generated_data: dict,
    request: QuestionGenerationRequest,
    resume_data: dict,
    role_analysis: dict,
    blueprint: dict,
) -> dict:
    """
    Repair questions that violate word-count or single-focus rules.

    Preserve all question fields except the question text.
    Keep the original blueprint, options and correct answers.
    """

    question_blueprint = {
        item["question_number"]: item
        for item in blueprint["question_blueprint"]
    }

    for repair_attempt in range(1, 5):

        if not isinstance(generated_data, dict):
            raise ValueError("Generated response must be a JSON object.")

        items = generated_data.get("questions")

        if not isinstance(items, list) or len(items) != 10:
            raise ValueError(
                "Question generation must return exactly 10 questions."
            )

        invalid_questions = []

        for item in items:
            if not isinstance(item, dict):
                raise ValueError(
                    "Every generated question must be an object."
                )

            number = item.get("question_number")
            question_type = item.get("question_type")
            question_text = item.get("question", "")

            if question_type not in ("Conceptual", "Practical", "Scenario"):
                raise ValueError(
                    f"Question {number} has unsupported type: "
                    f"{question_type!r}"
                )

            minimum, maximum = get_question_word_limits(
                request.experience_level
            )

            if not isinstance(question_text, str):
                question_text = ""
                word_count = 0
            else:
                word_count = len(
                    re.findall(r"\b[\w'-]+\b", question_text)
                )

            focus_valid = is_single_focus_question(question_text)
            length_valid = minimum <= word_count <= maximum

            if not length_valid or not focus_valid:

                reasons = []

                if not length_valid:
                    reasons.append(
                        f"Word count is {word_count}; "
                        f"required range is {minimum}-{maximum}."
                    )

                if not focus_valid:
                    reasons.append(
                        "The question contains multiple questions "
                        "or independent technical tasks."
                    )

                invalid_questions.append({
                    "question_number": number,
                    "question_type": question_type,
                    "word_count": word_count,
                    "minimum": minimum,
                    "maximum": maximum,
                    "single_focus_valid": focus_valid,
                    "repair_reasons": reasons,
                    "original_question": question_text,
                    "blueprint": question_blueprint.get(number),
                })

        print("\\n===== QUESTION VALIDATION DIAGNOSTICS =====")
        for invalid in invalid_questions:
            print(
                f"Question {invalid['question_number']} | "
                f"Type: {invalid['question_type']} | "
                f"Words: {invalid['word_count']} "
                f"(required {invalid['minimum']}-{invalid['maximum']}) | "
                f"Single focus: {invalid['single_focus_valid']} | "
                f"Reasons: {invalid['repair_reasons']} | "
                f"Text: {invalid['original_question']}"
            )
        print("===== END DIAGNOSTICS =====\\n")

        if not invalid_questions:
            print(
                "SUCCESS: All questions passed word-count "
                "and single-focus checks."
            )
            return generated_data

        if repair_attempt == 4:
            raise ValueError(
                "Questions still violate word-count or single-focus "
                "requirements after 3 targeted repair attempts."
            )

        print(
            f"Targeted repair {repair_attempt}/3: "
            f"Correcting {len(invalid_questions)} question(s)."
        )

        prompt = f"""
You are an expert technical interview question editor.

Your task is to correct ONLY the supplied invalid questions.

CANDIDATE TARGET ROLE:
{request.target_role}

EXPERIENCE LEVEL:
{request.experience_level}

JOB DESCRIPTION:
{request.job_description}

CANDIDATE RESUME:
{request.resume_text}

STRUCTURED RESUME:
{json.dumps(resume_data, ensure_ascii=False)}

ROLE ANALYSIS:
{json.dumps(role_analysis, ensure_ascii=False)}

QUESTIONS REQUIRING REPAIR:
{json.dumps(invalid_questions, indent=2, ensure_ascii=False)}

STRICT REPAIR REQUIREMENTS:

1. Return exactly one corrected question for each supplied question number.
2. Preserve the original question number and question type.
3. Preserve the original blueprint competency.
4. Do not create additional questions.
5. Do not modify questions that were not supplied.
6. Every question must follow the selected experience-level word limit.
7. Use the exact word-count range supplied in the experience prompt.
8. Do not shorten questions below the required minimum.
9. Do not add meaningless filler to reach the minimum.
10. Count words using the backend word-count rule.

ABSOLUTE SINGLE-FOCUS REQUIREMENT:

12. Every corrected question must ask exactly ONE thing.
13. Every question must test exactly ONE primary competency.
14. Do not combine two independent questions into one sentence.
15. Do not ask "what is X and why is it important?"
16. Do not ask "what is X and how does it work?"
17. Do not ask "explain X and describe Y."
18. Do not ask the candidate to perform multiple independent tasks.
19. Avoid combining separate requests using:
    - and why
    - and how
    - and what
    - and then
    - also
    - as well as
20. A question may contain background context, but it must ask
    only one clear technical question.
21. Use one question mark.
22. Use clear, natural English appropriate to the selected experience level.
23. Do not invent candidate projects, experience or responsibilities.
24. Keep all questions suitable for ordinary Indian IT interviews.
25. Match the technical depth to the selected experience level and resume evidence.
26. Do not add filler merely to satisfy word counts.

EXAMPLES:

INVALID:
"What does PRD stand for, and why is it important?"

VALID:
"What is the full form of PRD in product management?"

INVALID:
"What is the purpose of wireframes, and how do they help developers?"

VALID:
"What is the main purpose of wireframes during product design?"

INVALID:
"How did you create the API and connect the database?"

VALID:
"How did you connect your application to the database?"

IMPORTANT:
A question may contain background context and still ask one thing.
Do not reject a question merely because it contains the word "and".
Reject it only when it asks multiple independent questions or tasks.

Return ONLY valid JSON.

Required format:

{{
  "questions": [
    {{
      "question_number": 1,
      "question": "One corrected question"
    }}
  ]
}}
"""

        prompt += "\n\n" + load_experience_prompt(
            request.experience_level
        )
        response = gemini_service.generate_content(prompt)
        repaired_data = parse_json_response(response)

        repaired_items = repaired_data.get("questions")

        if not isinstance(repaired_items, list):
            raise ValueError(
                "Targeted repair returned an invalid questions list."
            )

        expected_numbers = {
            item["question_number"]
            for item in invalid_questions
        }

        received_numbers = set()

        for repaired_item in repaired_items:

            if not isinstance(repaired_item, dict):
                raise ValueError(
                    "Targeted repair returned an invalid question object."
                )

            number = repaired_item.get("question_number")
            corrected_text = repaired_item.get("question")

            # Gemini may return question numbers as strings.
            try:
                if isinstance(number, bool):
                    continue
                number = int(number)
            except (TypeError, ValueError):
                continue

            # Gemini sometimes returns extra questions. Ignore them;
            # only the requested question numbers are accepted.
            if number not in expected_numbers:
                continue

            if number in received_numbers:
                raise ValueError(
                    f"Targeted repair returned question {number} twice."
                )

            if (
                not isinstance(corrected_text, str)
                or not corrected_text.strip()
            ):
                raise ValueError(
                    f"Targeted repair returned empty text for question "
                    f"{number}."
                )

            received_numbers.add(number)

        if received_numbers != expected_numbers:
            missing = expected_numbers - received_numbers

            raise ValueError(
                f"Targeted repair did not return all requested questions: "
                f"{sorted(missing)}"
            )

        corrected_by_number = {
            item["question_number"]: item["question"].strip()
            for item in repaired_items
        }

        for original_item in items:
            number = original_item["question_number"]

            if number in corrected_by_number:
                original_item["question"] = corrected_by_number[number]

    raise ValueError(
        "Targeted repair could not satisfy all word-count and "
        "single-focus requirements after 3 targeted correction attempts."
    )


def balance_correct_answer_positions(data: dict) -> dict:
    """
    Rearrange option labels so correct answers are distributed
    across A, B, C and D without changing their actual content.
    """

    import random

    questions = data.get("questions")

    if not isinstance(questions, list) or len(questions) != 10:
        raise ValueError(
            "Cannot balance answers: exactly 10 questions are required."
        )

    letters = ["A", "B", "C", "D"]

    # Balanced distribution: A=3, B=3, C=2, D=2.
    target_positions = (
        ["A", "A", "A", "B", "B", "B", "C", "C", "D", "D"]
    )

    random.shuffle(target_positions)

    for index, item in enumerate(questions):

        options = item.get("options")
        correct_answer = str(
            item.get("correct_answer", "")
        ).strip().upper()

        if not isinstance(options, dict):
            raise ValueError(
                f"Question {index + 1} has invalid options."
            )

        if set(options.keys()) != set(letters):
            raise ValueError(
                f"Question {index + 1} must have options A, B, C and D."
            )

        if correct_answer not in letters:
            raise ValueError(
                f"Question {index + 1} has an invalid correct answer."
            )

        option_values = list(options.values())

        if len(set(option_values)) != 4:
            raise ValueError(
                f"Question {index + 1} contains duplicate options."
            )

        correct_text = options[correct_answer]

        distractors = [
            options[letter]
            for letter in letters
            if letter != correct_answer
        ]

        target = target_positions[index]

        reordered = {}
        distractor_index = 0

        for letter in letters:

            if letter == target:
                reordered[letter] = correct_text
            else:
                reordered[letter] = distractors[distractor_index]
                distractor_index += 1

        item["options"] = reordered
        item["correct_answer"] = target

    print(
        "SUCCESS: Correct answers balanced across A, B, C and D."
    )

    return data


def validate_generated_questions(
    data: dict,
    blueprint: dict,
    experience_level: str,
) -> list[Question]:
    """Validate Gemini output using Pydantic and blueprint rules."""

    if "questions" not in data:
        raise ValueError(
            "Gemini response is missing the questions field."
        )

    if not isinstance(data["questions"], list):
        raise ValueError("The questions field must be a list.")

    # Check question lengths first so retry feedback identifies
    # the exact question that needs correction.
    for index, item in enumerate(data["questions"], start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"Question {index} must be a JSON object."
            )

        question_text = item.get("question", "")
        question_type = item.get("question_type", "")

        if not isinstance(question_text, str):
            raise ValueError(
                f"Question {index} must contain text."
            )

        if not is_single_focus_question(question_text):
            raise ValueError(
                f"Question {index} failed single-focus validation. "
                f"Actual question: {question_text!r}. "
                f"Question mark count: {question_text.count('?')}. "
                "Check for multiple questions or combined independent tasks."
            )

        if question_type not in ("Conceptual", "Practical", "Scenario"):
            raise ValueError(
                f"Question {index} has unsupported type: {question_type!r}"
            )

        word_count = len(
            re.findall(r"\b[\w'-]+\b", question_text)
        )

        minimum, maximum = get_question_word_limits(experience_level)

        if not minimum <= word_count <= maximum:
            raise ValueError(
                f"Question {index} ({question_type}) contains "
                f"{word_count} words. Experience level "
                f"{experience_level} requires {minimum}-{maximum} words."
            )

    questions = [
        Question.model_validate(item)
        for item in data["questions"]
    ]

    validate_question_distribution(
        questions,
        blueprint["question_blueprint"],
    )

    return questions


def build_quality_evaluation_prompt(
    request: QuestionGenerationRequest,
    resume_data: dict,
    role_analysis: dict,
    blueprint: dict,
    questions: list[Question],
) -> str:
    """Build the independent assessment quality-review prompt."""

    return f"""
You are an independent senior technical assessment quality auditor.

Review all 10 generated questions.

TARGET ROLE:
{request.target_role}

JOB DESCRIPTION:
{request.job_description}

ORIGINAL RESUME:
{request.resume_text}

STRUCTURED RESUME:
{json.dumps(resume_data, indent=2)}

ROLE ANALYSIS:
{json.dumps(role_analysis, indent=2)}

SELECTED EXPERIENCE LEVEL:
{request.experience_level}

EXPERIENCE-LEVEL GUIDANCE:
{blueprint.get("experience_guidance", "")}

REQUIRED BLUEPRINT:
{json.dumps(blueprint["question_blueprint"], indent=2)}

GENERATED QUESTIONS:
{json.dumps(
    [question.model_dump(mode="json") for question in questions],
    indent=2
)}

CHECK EVERY QUESTION FOR:

1. Technical correctness.
2. Target-role relevance.
3. JD relevance.
4. Accurate resume references.
5. Correct category.
6. Correct difficulty.
7. Correct question type.
8. Question length compliance.
9. Clear and readable wording using simple English.
10. One specific competency per question.
11. Unique questions without unnecessary repetition.
12. Four plausible answer options written in simple, clear English.
13. Exactly one technically correct answer.
14. Correct answer positions must use A, B, C and D at least once.
15. No answer position may contain more than four correct answers.
16. No invented candidate projects or experience.
17. Exact alignment with its blueprint entry.
18. Avoid unnecessarily advanced vocabulary and complicated sentences.
19. Preserve technical depth and the assigned difficulty level.
20. Do not test English vocabulary instead of technical knowledge.
21. Ensure candidates with basic English skills can understand
    what each question is asking.
22. Match actual technical complexity to the selected experience level and assigned difficulty.
23. Confirm that question complexity is appropriate for the selected experience level.
24. Every question must ask exactly ONE thing.
25. Reject questions containing multiple independent technical tasks.
26. Reject questions combining two or more interrogative clauses.
27. Scenario-based questions must match the selected experience level.
28. Scenario-based difficulty must follow the approved experience-level mapping.
29. Every scenario must follow the selected experience-level word-count range.
30. Scenario questions must remain practical, resume-aligned, and single-focus.
29. Check that each question tests only one primary competency.
30. Reject LeetCode-style and competitive-programming questions.
31. Reject advanced questions unrelated to actual candidate experience.
32. JD-only technologies must be tested as general knowledge, never as assumed candidate experience.
33. Do not combine multiple project activities in one question.
34. Question difficulty must follow the approved experience-level mapping.
35. For 7-10 Years, preserve the blueprint's Intermediate difficulty while testing senior-level architecture, ownership, strategic decisions, trade-offs, and complex problem-solving.
35. Prefer straightforward Indian IT interview questions.
36. Evaluate practical job readiness, not competitive examination ability.

PROJECT AND TECHNOLOGY QUESTION VALIDATION:

37. Identify all blueprint entries marked is_project_based = true.
    Evaluate the corresponding generated questions individually.

38. When project evidence contains at least two distinct documented
    technologies, frameworks, libraries, databases, or development tools,
    at least TWO project-based questions MUST specifically ask about
    those technologies or tools.

39. Prefer questions about two different documented technologies
    or tools rather than repeating the same technology.

40. Technology questions must test the actual purpose, usage, or role
    of the documented technology within the candidate's project.

41. Do not count a question as technology-focused merely because
    a technology name appears in the question. It must genuinely
    test the candidate's understanding of that technology.

42. Do not approve questions that invent technologies, tools,
    project features, or candidate implementation responsibilities.

43. If fewer than two distinct technologies or tools are documented,
    do not reject the questions merely because two technology questions
    cannot be supported by the available resume evidence.

44. Preserve the existing project question allocation:
    project purpose, technology/tool, another technology/tool,
    and practical feature implementation, wherever evidence permits.

45. Do not change the existing question categories, difficulty,
    question types, total question count, or answer requirements.

EXPERIENCE-BASED WORD COUNT REQUIREMENTS:

Apply the selected experience-level word range to ALL 10 questions,
including Fundamentals, Intermediate and Scenario-Based questions.

- 0–3 Years: 10–20 words.
- 3–5 Years: 15–25 words.
- 5–7 Years: 20–30 words.
- 7–10 Years: 25–35 words.

Count words using the backend word-count rule:
re.findall(r"\\b[\\w'-]+\\b", question_text).

Do not approve questions outside the selected experience-level range.
Do not add meaningless filler to satisfy word counts.
Every question must test one primary competency.
Use clear English.
Scenario questions must use one realistic workplace situation and ask one clear question.
Do not turn scenarios into lengthy or complex system-design examinations.

MANDATORY CATEGORY DISTRIBUTION:

- Fundamentals: exactly 3 questions.
- Intermediate: exactly 5 questions.
- Scenario-Based: exactly 2 questions.
- Total: exactly 10 questions.

The category distribution must match the required blueprint.
Difficulty is a separate dimension and must adapt to experience level.
Do not use the old Basic/Intermediate/Intermediate distribution as a
replacement for the three mandatory question categories.

Reject questions that violate important requirements.

A JD-only skill can be tested as general knowledge.
A project question must not invent candidate experience.
A hypothetical scenario must not be presented as an actual candidate
experience.

Return ONLY valid JSON:

{{
    "approved": true,
    "issues": []
}}

If there are problems:

{{
    "approved": false,
    "issues": [
        "Question 4 exceeds its permitted word count."
    ]
}}

Be strict, objective and specific.
"""


def evaluate_question_quality(
    request: QuestionGenerationRequest,
    resume_data: dict,
    role_analysis: dict,
    blueprint: dict,
    questions: list[Question],
) -> dict:
    """Use Gemini as an independent question-quality evaluator."""

    prompt = build_quality_evaluation_prompt(
        request,
        resume_data,
        role_analysis,
        blueprint,
        questions,
    )

    prompt += "\n\n" + load_experience_prompt(
        request.experience_level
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
    """Generate personalized, validated interview questions."""

    if not request.resume_text.strip():
        raise ValueError("Resume text cannot be empty.")

    if not request.target_role.strip():
        raise ValueError("Target role cannot be empty.")

    if not request.job_description.strip():
        raise ValueError("Job description cannot be empty.")

    print("STEP 1: Analyzing candidate resume...")

    resume_data = resume_analysis_service.analyze_resume(
        request.resume_text
    )

    print("STEP 1.5: Analysing candidate projects...")

    project_analysis = project_analysis_service.analyze_projects(
        resume_text=request.resume_text,
        resume_data=resume_data,
    )

    # Make detailed project evidence available to all later pipeline stages.
    resume_data["projects"] = project_analysis.get("projects", [])
    resume_data["project_analysis"] = project_analysis

    print(
        "Project analysis completed:",
        project_analysis.get("total_projects", 0),
        "project(s) identified."
    )

    print("STEP 2: Analyzing target role and JD...")

    role_analysis = role_analysis_service.analyze(
        resume_text=request.resume_text,
        job_description=request.job_description,
        target_role=request.target_role,
        resume_data=resume_data,
        mandatory_skills=request.mandatory_skills,
        preferred_skills=request.preferred_skills,
    )

    print("STEP 3: Creating personalized question blueprint...")

    blueprint = topic_selection_service.create_blueprint(
        role_analysis=role_analysis,
        resume_data=resume_data,
        experience_level=request.experience_level,
    )

    print("STEP 3.5: Enforcing experience-based difficulty...")

    blueprint = apply_experience_difficulty(
        blueprint=blueprint,
        experience_level=request.experience_level,
    )

    if len(blueprint["question_blueprint"]) != 10:
        raise ValueError(
            "Topic selection must produce exactly 10 questions."
        )

    previous_feedback = ""

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):

        print(
            f"STEP 4: Gemini generation attempt "
            f"{attempt}/{MAX_GENERATION_ATTEMPTS}..."
        )

        try:
            generation_prompt = build_generation_prompt(
                request=request,
                resume_data=resume_data,
                role_analysis=role_analysis,
                blueprint=blueprint,
                previous_feedback=previous_feedback,
            )

            experience_prompt = load_experience_prompt(
                request.experience_level
            )
            generation_prompt += "\n\n" + experience_prompt

            ai_response = gemini_service.generate_content(
                generation_prompt
            )

            generated_data = parse_json_response(ai_response)


            generated_data = enforce_generated_question_difficulty(


                generated_data=generated_data,


                blueprint=blueprint,


            )

            print("STEP 4.5: Repairing questions with invalid word counts...")

            generated_data = repair_question_lengths(
                generated_data=generated_data,
                request=request,
                resume_data=resume_data,
                role_analysis=role_analysis,
                blueprint=blueprint,
            )

            print("STEP 5: Validating generated questions...")

            generated_data = balance_correct_answer_positions(
                generated_data
            )

            questions = validate_generated_questions(
                generated_data,
                blueprint,
                request.experience_level,
            )

            print("STEP 6: Running independent quality evaluation...")

            evaluation = evaluate_question_quality(
                request=request,
                resume_data=resume_data,
                role_analysis=role_analysis,
                blueprint=blueprint,
                questions=questions,
            )

            if evaluation["approved"] is True:

                print("SUCCESS: All 10 questions approved.")

                return QuestionGenerationResponse(
                    target_role=request.target_role,
                    experience_level=request.experience_level,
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




def enforce_generated_question_difficulty(generated_data: dict, blueprint: dict) -> dict:
    """Apply planned difficulty to every generated question."""

    questions = generated_data.get("questions")
    planned = blueprint.get("question_blueprint", [])

    if not isinstance(questions, list) or len(questions) != 10:
        raise ValueError("Gemini must generate exactly 10 questions.")

    if len(planned) != 10:
        raise ValueError("Blueprint must contain exactly 10 questions.")

    planned_by_number = {
        index: item for index, item in enumerate(planned, start=1)
    }

    seen = set()

    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Invalid generated question.")

        try:
            number = int(question.get("question_number"))
        except (TypeError, ValueError):
            raise ValueError("Invalid generated question number.")

        if number not in planned_by_number or number in seen:
            raise ValueError(f"Invalid or duplicate question number: {number}")

        expected = planned_by_number[number].get("difficulty")

        if expected not in ("Basic", "Intermediate"):
            raise ValueError(
                f"Invalid blueprint difficulty for question {number}: {expected}"
            )

        question["question_number"] = number
        question["difficulty"] = expected
        seen.add(number)

    if seen != set(range(1, 11)):
        raise ValueError("Generated question numbers must be 1 through 10.")

    return generated_data


class QuestionGenerationService:

    def generate_questions(self, request):
        return generate_questions(request)


question_generation_service = QuestionGenerationService()
