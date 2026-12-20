import json
import re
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
from app.services.role_analysis_service import role_analysis_service
from app.services.topic_selection_service import topic_selection_service


MAX_GENERATION_ATTEMPTS = 3

CATEGORY_COUNTS = {
    QuestionCategory.CORE_TECHNICAL: 3,
    QuestionCategory.ADVANCED_TECHNICAL: 2,
    QuestionCategory.PROJECT_BASED: 2,
    QuestionCategory.SCENARIO_BASED: 2,
    QuestionCategory.JD_ALIGNMENT: 1,
}

DIFFICULTY_COUNTS = {
    Difficulty.BASIC: 3,
    Difficulty.INTERMEDIATE: 5,
    Difficulty.DIFFICULT: 2,
}

QUESTION_TYPE_COUNTS = {
    QuestionType.CONCEPTUAL: 3,
    QuestionType.PRACTICAL: 4,
    QuestionType.SCENARIO: 3,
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

    difficulty_counts = Counter(
        question.difficulty for question in questions
    )

    question_type_counts = Counter(
        question.question_type for question in questions
    )

    if category_counts != CATEGORY_COUNTS:
        raise ValueError(
            f"Incorrect category distribution: {category_counts}"
        )

    if difficulty_counts != DIFFICULTY_COUNTS:
        raise ValueError(
            f"Incorrect difficulty distribution: {difficulty_counts}"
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


def build_generation_prompt(
    request: QuestionGenerationRequest,
    resume_data: dict,
    role_analysis: dict,
    blueprint: dict,
    previous_feedback: str = "",
) -> str:
    """Build the personalized Gemini question-generation prompt."""

    blueprint_questions = blueprint["question_blueprint"]

    return f"""
You are a senior technical interviewer and assessment designer.

Generate exactly 10 personalized technical multiple-choice questions.

CANDIDATE INPUTS

TARGET ROLE:
{request.target_role}

JOB DESCRIPTION:
{request.job_description}

CANDIDATE RESUME:
{request.resume_text}

STRUCTURED RESUME ANALYSIS:
{json.dumps(resume_data, indent=2)}

ROLE AND SKILL ANALYSIS:
{json.dumps(role_analysis, indent=2)}

PERSONALIZED QUESTION BLUEPRINT:
{json.dumps(blueprint_questions, indent=2)}

QUESTION BLUEPRINT IS MANDATORY.

For each question, follow its exact:
- question_number
- category
- difficulty
- question_type
- related_skill
- question_focus
- project_evidence
- experience_evidence
- instruction

Do not change the planned distribution or reorder the blueprint.

RESUME-BASED PROJECT AND EXPERIENCE QUESTIONS

1. When question_focus is "project", ask about the actual project
   supplied in project_evidence.
2. When question_focus is "work_experience", ask about the actual
   job experience supplied in experience_evidence.
3. Ask about implementation, architecture, technologies, decisions,
   responsibilities or challenges supported by the evidence.
4. Ask about the candidate's actual contribution where the resume
   provides enough information.
5. Never invent responsibilities, tools, achievements or results.
6. If evidence is missing, ask a general technical question instead.
7. Academic projects are valid project evidence.
8. Do not assume that every candidate has professional experience.

ASSESSMENT DISTRIBUTION

Categories:
- Core Technical Skills: 3
- Advanced Technical Knowledge: 2
- Real-World Project-Based: 2
- Scenario-Based / Problem-Solving: 2
- JD & Role Alignment: 1

Difficulty:
- Basic: 3 (30%)
- Intermediate: 5 (50%)
- Difficult: 2 (20%)

Question types:
- Conceptual: 3
- Practical: 4
- Scenario: 3

QUESTION LENGTH AND READABILITY

Follow these standards strictly.

MANDATORY WORD-COUNT SELF-CHECK BEFORE OUTPUT:

1. Draft all 10 questions according to the supplied blueprint.
2. Count the words in every question before returning JSON.
3. TARGET 27-32 words for Conceptual questions.
4. TARGET 27-32 words for Practical questions.
5. TARGET 45-55 words for Scenario questions.
6. These are generation targets, not replacements for the required limits.
7. Required limits: Conceptual and Practical 20-40 words;
   Scenario 35-70 words.
8. If a question is below its target, add meaningful technical context,
   constraints, or a clear competency being assessed.
9. If a question exceeds its target, remove unnecessary wording.
10. Recount every question after editing it.
11. Never use filler words just to reach a word-count target.
12. Do not change the question blueprint to satisfy word limits.
13. Check all 10 questions before returning the final JSON.
14. Never return a question outside its required word range.


1. Conceptual questions: 20–40 words.
2. Practical questions: 20–40 words.
3. Scenario questions: 35–70 words.
4. Regular questions should normally occupy 1–3 lines.
5. Scenario questions should normally occupy 3–5 lines.
6. Line count is a readability guideline, not a word-count substitute.
7. Each question must test one specific concept or competency.
8. Use simple, professional and understandable English.
9. Avoid unnecessary background information and complicated wording.
10. Include enough context to make the question unambiguous.

SIMPLE ENGLISH - MANDATORY FOR EVERY QUESTION

1. Use simple, common English words and short, clear sentences.
2. Write questions so candidates with basic English skills can
   understand what is being asked.
3. Avoid unnecessarily advanced vocabulary, long sentence structures,
   idioms, and complicated expressions.
4. Keep important technical terms when they are needed to test
   the candidate's knowledge.
5. Explain the situation clearly without adding unnecessary details.
6. Use simple English in all four answer options as well.
7. Preserve the original technical concept, competency and difficulty.
8. Do not make a Difficult question easier just to simplify its English.
9. Difficult questions must still test deeper reasoning,
   problem-solving, trade-offs and decision-making.
10. Test technical knowledge and thinking ability, not English
    vocabulary or reading complexity.
11. Prefer direct questions such as "What would you do?" or
    "Which approach is best?" when appropriate.
12. A candidate should understand the question without needing
    to search for the meaning of complicated English words.

QUESTION TYPE DEFINITIONS

Conceptual:
Test understanding of a technical concept, principle or fundamental.

Practical:
Test how a technical skill or technology is applied in development.

Scenario:
Present a realistic hypothetical technical situation requiring analysis,
troubleshooting, problem-solving or decision-making.

DIFFICULTY DEFINITIONS

Basic:
Test foundational knowledge and straightforward understanding.

Intermediate:
Test practical application and the ability to select an appropriate
technical approach.

Difficult:
Test deeper reasoning, trade-offs, architecture, optimization,
security or complex problem-solving.

CATEGORY DEFINITIONS

Core Technical Skills:
Fundamental technologies and concepts required for the target role.

Advanced Technical Knowledge:
Advanced architecture, optimization, scalability, security or deeper
technical concepts.

Real-World Project-Based:
Assess actual projects, implementation choices and challenges supported
by the candidate's resume.

Scenario-Based / Problem-Solving:
Assess hypothetical technical incidents and decision-making.

JD & Role Alignment:
Assess an important job-description responsibility or requirement.

RESUME ACCURACY

1. Never invent projects, technologies, experience or achievements.
2. Use actual project evidence supplied in the blueprint.
3. Do not claim that the candidate used a technology unless the resume
   supports that claim.
4. If a JD skill is absent from the resume, test general knowledge only.
5. Never describe a JD-only skill as candidate experience.
6. Do not invent project metrics, responsibilities or achievements.
7. Keep resume_alignment factually accurate.
8. If no project evidence exists, ask a general practical question
   without pretending the candidate completed a specific project.
9. If work experience exists, use the supplied experience evidence
   for the planned experience-based question.
10. If professional experience does not exist, use actual academic
    projects or practical technical knowledge.
11. Ask about the candidate's contribution only when supported by
    the resume.
12. Never turn a hypothetical responsibility into actual work history.

ROLE RELEVANCE

1. The target role is the primary role.
2. Use the JD to identify employer expectations and responsibilities.
3. Do not allow the JD title to override the target role.
4. Do not include unrelated AI, ML or LLM questions unless relevant
   to the target role or JD.

MULTIPLE-CHOICE RULES

1. Every question must have exactly four options: A, B, C and D.
2. Exactly ONE option must be technically correct.
3. The other three options must be plausible but incorrect.
4. Avoid silly, unrelated or obviously incorrect distractors.
5. Keep answer options concise and clear.
6. Do not reveal the correct answer in the question text.
7. Set correct_answer to the correct option letter.
8. Do not provide explanations.
9. Do not repeat questions or test the same concept unnecessarily.
10. Vary the correct answer positions across A, B, C and D.
11. Use all four answer positions at least once.
12. Do not place the correct answer in the same position more than
    four times across the 10 questions.
13. Do not follow a predictable answer-position pattern.
14. Ensure the correct answer is genuinely correct, regardless of
    its letter position.

OUTPUT FORMAT

Return ONLY valid JSON in this structure:

{{
    "questions": [
        {{
            "question_number": 1,
            "question": "Question text",
            "question_type": "Conceptual",
            "category": "Core Technical Skills",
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

Do not include Markdown fences.
Do not include explanations outside JSON.

PREVIOUS VALIDATION FEEDBACK:
{previous_feedback}
"""



def repair_question_lengths(
    generated_data: dict,
    request: QuestionGenerationRequest,
    resume_data: dict,
    role_analysis: dict,
    blueprint: dict,
) -> dict:
    """
    Rewrite only questions that violate their required word counts.
    Preserve all other question fields and blueprint assignments.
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
                raise ValueError("Every generated question must be an object.")

            number = item.get("question_number")
            question_type = item.get("question_type")
            question_text = item.get("question", "")

            if question_type in ("Conceptual", "Practical"):
                minimum, maximum = 20, 40
            elif question_type == "Scenario":
                minimum, maximum = 35, 70
            else:
                continue

            if not isinstance(question_text, str):
                word_count = 0
            else:
                word_count = len(
                    re.findall(r"\b[\w'-]+\b", question_text)
                )

            if not minimum <= word_count <= maximum:
                invalid_questions.append({
                    "question_number": number,
                    "question_type": question_type,
                    "word_count": word_count,
                    "minimum": minimum,
                    "maximum": maximum,
                    "original_question": question_text,
                    "blueprint": question_blueprint.get(number),
                })

        if not invalid_questions:
            print("SUCCESS: All question word counts are valid.")
            return generated_data

        if repair_attempt == 4:
            raise ValueError(
                "Question word counts remain invalid after 3 targeted repairs."
            )

        print(
            f"Targeted repair {repair_attempt}/3: "
            f"Correcting {len(invalid_questions)} question(s)."
        )

        prompt = f"""
You are an expert technical interview question editor.

Rewrite ONLY the questions listed below that violate their word limits.

CANDIDATE TARGET ROLE:
{request.target_role}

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

STRICT RULES:

1. Return exactly one corrected question for each supplied question number.
2. Do not create additional questions.
3. Preserve the original question number.
4. Preserve the original question type and blueprint competency.
5. Conceptual and Practical questions must contain 20-40 words.
6. Scenario questions must contain 35-70 words.
7. Prefer 27-32 words for Conceptual and Practical questions.
8. Prefer 45-55 words for Scenario questions.
9. Count words using this rule: words are tokens matching
   the regular expression \\b[\\w'-]+\\b.
10. Ask one clear technical question that tests one competency.
11. Use simple, common English and short, clear sentences.
12. Keep necessary technical terms, but avoid unnecessarily advanced
    vocabulary and complicated sentence structures.
13. Preserve the original technical difficulty and reasoning level.
14. Do not make a difficult question easier while simplifying
    its language.
15. Use simple English without inventing or changing candidate experience.
16. Do not add filler just to increase the word count.
17. Do not rewrite questions that were not supplied.
18. Return only valid JSON, without Markdown.

Required JSON format:

{{
  "questions": [
    {{
      "question_number": 1,
      "question": "Corrected question text"
    }}
  ]
}}
"""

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
                    f"Targeted repair returned unexpected question number: {number}"
                )

            if number in received_numbers:
                raise ValueError(
                    f"Targeted repair returned question {number} more than once."
                )

            if not isinstance(corrected_text, str) or not corrected_text.strip():
                raise ValueError(
                    f"Targeted repair returned empty text for question {number}."
                )

            received_numbers.add(number)

        if received_numbers != expected_numbers:
            missing = expected_numbers - received_numbers
            raise ValueError(
                f"Targeted repair did not return all requested questions: {sorted(missing)}"
            )

        corrected_by_number = {
            item["question_number"]: item["question"].strip()
            for item in repaired_items
        }

        for original_item in items:
            number = original_item["question_number"]

            if number in corrected_by_number:
                # Only the question text changes.
                # Options, answer, category, difficulty and alignment stay intact.
                original_item["question"] = corrected_by_number[number]

    raise ValueError(
        "Targeted repair could not satisfy all question word limits "
        "after 3 correction attempts."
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

        word_count = len(
            re.findall(r"\b[\w'-]+\b", question_text)
        )

        if question_type in ("Conceptual", "Practical"):
            minimum, maximum = 20, 40
        elif question_type == "Scenario":
            minimum, maximum = 35, 70
        else:
            continue

        if not minimum <= word_count <= maximum:
            raise ValueError(
                f"Question {index} ({question_type}) contains "
                f"{word_count} words. Required: {minimum}-{maximum} "
                "words. Rewrite this question and recount its words."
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
15. Exact alignment with its blueprint entry.
16. Avoid unnecessarily advanced vocabulary and complicated sentences.
17. Preserve technical depth and the assigned difficulty level.
18. Do not test English vocabulary instead of technical knowledge.
19. Ensure candidates with basic English skills can understand
    what each question is asking.
20. Difficult questions must still require deeper technical reasoning.

WORD LIMITS:

- Conceptual: 20–40 words.
- Practical: 20–40 words.
- Scenario: 35–70 words.

DISTRIBUTION:

- Basic: 3.
- Intermediate: 5.
- Difficult: 2.
- Conceptual: 3.
- Practical: 4.
- Scenario: 3.

Category distribution must match the required blueprint.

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
