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
    """Load the separate prompt for the selected experience level."""

    prompt_files = {
        "0-3 Years": "0_3_years/prompt.txt",
        "3-5 Years": "3_5_years/prompt.txt",
        "5-7 Years": "5_7_years/prompt.txt",
        "7-10 Years": "7_10_years/prompt.txt",
    }

    filename = prompt_files.get(experience_level)

    if not filename:
        raise ValueError(
            f"Unsupported experience level: {experience_level}"
        )

    prompt_path = (
        Path(__file__).resolve().parents[1]
        / "prompts"
        / "experience_levels"
        / filename
    )

    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"Experience prompt not found: {prompt_path}"
        )

    return prompt_path.read_text(encoding="utf-8")


def get_question_word_limits(experience_level: str) -> tuple[int, int]:
    """Return the approved question word-count range."""

    limits = {
        "0-3 Years": (10, 30),
        "3-5 Years": (30, 40),
        "5-7 Years": (40, 50),
        "7-10 Years": (50, 60),
    }

    if experience_level not in limits:
        raise ValueError(
            f"Unsupported experience level: {experience_level}"
        )

    return limits[experience_level]


def get_experience_difficulty(experience_level: str) -> tuple[str, str]:
    """
    All generated questions must remain Basic for every experience level.
    Experience level may guide relevance, but must never increase difficulty.
    """

    normalized = experience_level.lower().replace(" ", "")

    allowed_levels = {
        "0-3years",
        "3-5years",
        "5-7years",
        "7-10years",
    }

    if normalized not in allowed_levels:
        raise ValueError(
            f"Unsupported experience level: {experience_level}"
        )

    return "Basic", (
        "ALL TEN QUESTIONS MUST BE BASIC. "
        "Keep Fundamentals, Intermediate and Scenario-Based questions "
        "beginner-friendly. Experience level may guide the relevance "
        "of examples, but must never increase question difficulty. "
        "Use simple English and test only basic technical knowledge."
    )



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
    """
    Override topic-selection difficulty with the approved
    experience-based difficulty.
    """

    difficulty, guidance = get_experience_difficulty(
        experience_level
    )

    items = blueprint.get("question_blueprint", [])

    if len(items) != 10:
        raise ValueError(
            "Difficulty calibration requires exactly 10 blueprint entries."
        )

    for item in items:
        item["difficulty"] = difficulty

    blueprint["experience_guidance"] = guidance

    print(
        f"SUCCESS: Experience difficulty calibrated to {difficulty} "
        f"for {experience_level}."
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
5. For 5-7 Years and 7-10 Years, both Scenario-Based questions must be Intermediate.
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
- 7-10 Years: You may add slightly more responsibility, but the question
  must still remain Basic, short, and easy to understand.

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
- Each must contain only one short sentence.
- Each must contain no more than 29 words.
- Each must be easy for a beginner to understand.
- Rewrite any lengthy, complicated, or multi-part scenario.
- Both questions must have Basic difficulty.
- Preserve the required 3 Fundamentals + 5 Intermediate + 2
  Scenario-Based distribution.
- Preserve the existing JSON response structure.

These rules override any conflicting instructions that ask for longer,
more detailed, advanced, or complex Scenario-Based questions.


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

10. Keep project-based questions short, practical, beginner-friendly,
    and Basic difficulty for ALL experience levels.

11. Experience level may change which documented project detail
    is selected, but must never introduce unsupported complexity.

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
- Intermediate questions.
- Practical knowledge of actual responsibilities.
- Common workplace troubleshooting.
- Realistic implementation decisions.
- Basic architecture understanding where supported by experience.

NEVER interpret experience as permission to generate extremely
difficult or competitive-programming questions.

The words Intermediate and Scenario-Based are category labels.
They do not mean advanced or difficult examination questions.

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
Maximum 29 words.
Preferred 15-22 words.

CONCEPTUAL:
10-29 words.

PRACTICAL:
10-29 words.

SCENARIO:
10-29 words.
Use one short, simple situation and ask only one clear question.
Keep the situation beginner-friendly and easy to understand.

The same 10-29 word limit applies to all three question types.

The word limit is not permission to make questions complicated.
Use simple English and avoid unnecessary technical filler.

Count using:

\\b[\\w'-]+\\b

IMPORTANT:

The word limit is not permission to make questions complicated.

Use simple English and short sentences.

Do not add technical filler merely to increase word count.

Conceptual and Practical questions must remain clear and readable.

Scenario-Based questions must contain only one short sentence,
approximately 10-29 words and no more than 1 to 1.5 lines.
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
      "difficulty": "Basic",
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
22. Scenario questions are also beginner-friendly.

If any question violates these rules, rewrite it before
returning the JSON.

PREVIOUS VALIDATION FEEDBACK:

{previous_feedback}

============================================================
FINAL BASIC-LEVEL QUESTION RULES - DECEMBER 2026
============================================================

YOUR TASK:
Generate exactly 10 simple multiple-choice interview questions.

MOST IMPORTANT RULE:
Question difficulty MUST follow the selected experience level.

EXACT DIFFICULTY MAPPING:

0-3 Years:
- Fundamentals: Basic
- Intermediate: Basic
- Scenario-Based: Basic

3-5 Years:
- Fundamentals: Basic
- Intermediate: Intermediate
- Scenario-Based: Intermediate

5-7 Years:
- Fundamentals: Intermediate
- Intermediate: Intermediate
- Scenario-Based: Intermediate

7-10 Years:
- Fundamentals: Intermediate
- Intermediate: Intermediate
- Scenario-Based: Intermediate

Never generate Difficult questions.
Do not make questions more advanced than the candidate's documented experience.
Keep language clear and understandable while adapting technical depth to experience.

EXACT QUESTION DISTRIBUTION:

1. Fundamentals: 3 questions.
2. Intermediate: 5 questions.
3. Scenario-Based: 2 questions.

IMPORTANT:
These are category names only.

The Intermediate category must also contain BASIC questions.
The Scenario-Based category must also contain BASIC questions.

Do not increase question difficulty because of the category name.

QUESTION TYPES:

1. Conceptual: 3 questions.
2. Practical: 5 questions.
3. Scenario: 2 questions.

SIMPLE ENGLISH:

- Write questions in natural, everyday English.
- Use short and direct sentences.
- Ask only one thing in each question.
- Use words that students and freshers commonly understand.
- Avoid complicated grammar.
- Avoid long explanations inside questions.
- Avoid unnecessary technical vocabulary.
- Avoid confusing or tricky wording.
- Avoid questions that require deep technical knowledge.
- Avoid questions with multiple steps or conditions.

RESUME-BASED QUESTIONS:

- Use the candidate's resume as the main source.
- Use the target role and job description as supporting information.
- Select skills and technologies actually mentioned in the resume.
- Ask simple questions about what those technologies do.
- Ask basic questions about the candidate's actual projects.
- Keep questions relevant to the selected target role.
- Never invent projects, skills, experience, or responsibilities.
- Do not ask unrelated questions just because a technology appears
  somewhere in the resume.

INTERMEDIATE CATEGORY:

Generate exactly 5 questions based on the selected experience level.

For 0-3 Years:
- Keep questions Basic, practical, and beginner-friendly.

For 3-5 Years:
- Use Intermediate difficulty.
- Test application of concepts, implementation, and everyday problem-solving.

For 5-7 Years:
- Use Intermediate difficulty.
- Test practical engineering, debugging, decision-making, and realistic challenges.

For 7-10 Years:
- Use Intermediate difficulty.
- Test deeper technical reasoning, architecture, ownership, and trade-offs when supported by resume evidence.

SCENARIO-BASED CATEGORY:

Generate exactly 2 questions.

For 0-3 Years:
- Use simple, beginner-friendly scenarios with Basic difficulty.

For 3-5 Years:
- Use practical workplace situations with Intermediate difficulty.

For 5-7 Years:
- Use realistic engineering challenges and decision-making with Intermediate difficulty.

For 7-10 Years:
- Use experience-appropriate situations involving technical ownership, architecture, trade-offs, or complex problem-solving with Intermediate difficulty, only when supported by resume evidence.

Every scenario must:
- Describe one realistic situation.
- Ask exactly one clear question.
- Test one primary competency.
- Have four options and exactly one correct answer.
- Follow the selected experience-level word-count range.
- Be based on the candidate's actual resume evidence.

Example:

A user cannot log in to your application. What should you do first?

A. Understand the login problem.
B. Ignore the user.
C. Remove the login feature.
D. Stop the application.

The scenario must not require advanced troubleshooting,
complex decision-making, or multiple steps.

EXPERIENCE LEVEL:

The selected experience level must not increase difficulty.

For all four experience levels:
0-3 Years
3-5 Years
5-7 Years
7-10 Years

Generate all ten questions at BASIC level.

OPTIONS AND ANSWERS:

- Provide exactly four options: A, B, C, and D.
- Keep every option simple and understandable.
- Include exactly one correct answer.
- Make the correct answer factually correct.
- Avoid confusing or nearly identical options.
- Include the correct_answer field using A, B, C, or D.
- Balance correct answer positions across A, B, C, and D where possible.

FINAL SELF-CHECK:

Before returning the questions, check all ten individually.

1. Is the question BASIC?
2. Can an ordinary fresher understand it?
3. Is the English simple?
4. Is the question short and clear?
5. Is it relevant to the resume or target role?
6. Are all four options understandable?
7. Is there exactly one correct answer?

If a question is even slightly advanced, rewrite it into a
simpler beginner-level question.

Do not return a question just because it satisfies the category.
Every category must follow the same BASIC difficulty rule.

PRESERVE THE EXISTING OUTPUT:

- Keep all existing JSON field names.
- Keep the existing JSON response structure.
- Keep resume_alignment and jd_alignment.
- Keep question_number, question_type, category, related_skill,
  difficulty, options, and correct_answer.
- Do not change response parsing.
- Do not change validation logic.
- Return exactly ten questions.

FINAL PRIORITY:

Follow the selected experience level for question depth and difficulty.

Preserve the approved difficulty mapping:
- 0-3 Years: all questions Basic.
- 3-5 Years: Fundamentals Basic; other categories Intermediate.
- 5-7 Years: all questions Intermediate.
- 7-10 Years: all questions Intermediate.

Never generate Difficult questions.
Follow the approved word-count range for every question.
Keep all questions grounded in the candidate's resume.

============================================================
END OF FINAL BASIC-LEVEL QUESTION RULES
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
                "requirements after 3 targeted repairs."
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
"What does PRD stand for in product management, and what is its full form?"

INVALID:
"What is the purpose of wireframes, and how do they help developers?"

VALID:
"What is the main purpose of wireframes during product design?"

INVALID:
"How did you create the API and connect the database?"

VALID:
"How did you connect your application to the database?"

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

            if number not in expected_numbers:
                raise ValueError(
                    f"Targeted repair returned unexpected question "
                    f"number: {number}"
                )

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
        "single-focus requirements after 3 correction attempts."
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
22. Intermediate is a category/difficulty label, not a requirement for advanced reasoning.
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
35. Never generate Difficult questions.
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

Apply the selected experience-level limit to ALL 10 questions,
including Fundamentals, Intermediate and Scenario-Based questions.

- 0–3 Years: 10–30 words (maximum 30 words).
- 3–5 Years: 30–40 words.
- 5–7 Years: 40–50 words.
- 7–10 Years: 50–60 words.

Count words using the backend word-count rule:
re.findall(r"\\b[\\w'-]+\\b", question_text).

Do not approve a question outside its selected experience-level range.
Do not add meaningless filler to satisfy word counts.
Every question must remain focused on one primary competency.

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


class QuestionGenerationService:

    def generate_questions(self, request):
        return generate_questions(request)


question_generation_service = QuestionGenerationService()
