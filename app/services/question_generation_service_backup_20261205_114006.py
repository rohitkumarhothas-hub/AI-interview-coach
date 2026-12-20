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


def build_generation_prompt(
    request: QuestionGenerationRequest,
    resume_data: dict,
    role_analysis: dict,
    blueprint: dict,
    previous_feedback: str = "",
) -> str:
    """Build the personalized Gemini question-generation prompt."""

    blueprint_questions = blueprint["question_blueprint"]

    return (f"""\nYou are a senior technical interviewer and assessment designer.\n\nGenerate exactly 10 personalized technical multiple-choice questions.\n\nCANDIDATE INPUTS\n\nTARGET ROLE:\n{request.target_role}\n\nJOB DESCRIPTION:\n{request.job_description}\n\nCANDIDATE RESUME:\n{request.resume_text}\n\nSTRUCTURED RESUME ANALYSIS:\n{json.dumps(resume_data, indent=2)}\n\nROLE AND SKILL ANALYSIS:\n{json.dumps(role_analysis, indent=2)}\n\nSELECTED EXPERIENCE LEVEL:\n{request.experience_level}\n\nEXPERIENCE-LEVEL GUIDANCE:\n{blueprint.get('experience_guidance', '')}\n\nPERSONALIZED QUESTION BLUEPRINT:\n{json.dumps(blueprint_questions, indent=2)}\n\nQUESTION BLUEPRINT IS MANDATORY.\n\nFor each question, follow its exact:\n- question_number\n- category\n- difficulty\n- question_type\n- related_skill\n- question_focus\n- project_evidence\n- experience_evidence\n- instruction\n\nDo not change the planned distribution or reorder the blueprint.\n\nRESUME-BASED PROJECT AND EXPERIENCE QUESTIONS\n\n1. Read the question_focus, project_evidence and\n   experience_evidence supplied for each question.\n2. Use project_evidence when the question concerns a project or\n   when project details help assess the planned competency.\n3. Use experience_evidence when the question concerns professional\n   experience or responsibilities supported by the resume.\n4. Interpret question_focus by its meaning. Do not depend on exact\n   keyword matches such as "project" or "work_experience".\n5. Ask about implementation, architecture, technologies, decisions,\n   responsibilities or challenges supported by the evidence.\n6. Ask about the candidate's actual contribution where the resume\n   provides enough information.\n7. Never invent responsibilities, tools, achievements or results.\n8. If relevant evidence is missing, ask a general technical question\n   instead.\n9. Academic projects are valid project evidence.\n10. Do not assume that every candidate has professional experience.\n\nASSESSMENT DISTRIBUTION\n\nGenerate exactly 10 questions with this mandatory category distribution:\n\n- Fundamentals: exactly 3 questions.\n- Intermediate: exactly 5 questions.\n- Scenario-Based: exactly 2 questions.\n\nQuestion types:\n- Conceptual: exactly 3 questions.\n- Practical: exactly 5 questions.\n- Scenario: exactly 2 questions.\n\nDifficulty is a separate dimension.\nFollow the difficulty assigned to each question in the blueprint.\nAdapt difficulty to the candidate's selected experience level.\nNever enforce a fixed difficulty distribution across candidates.\n\nThe resume is the primary source of candidate-specific questions.\nThe target role and job description provide supporting relevance.\n\nQUESTION LENGTH AND READABILITY\n\nFollow these standards strictly.\n\nMANDATORY WORD-COUNT SELF-CHECK BEFORE OUTPUT:\n\n1. Draft all 10 questions according to the supplied blueprint.\n2. Count the words in every question before returning JSON.\n3. TARGET 27-32 words for Conceptual questions.\n4. TARGET 27-32 words for Practical questions.\n5. TARGET 45-55 words for Scenario questions.\n6. These are generation targets, not replacements for the required limits.\n7. Required limits: Conceptual and Practical 20-40 words;\n   Scenario 35-70 words.\n8. If a question is below its target, add meaningful technical context,\n   constraints, or a clear competency being assessed.\n9. If a question exceeds its target, remove unnecessary wording.\n10. Recount every question after editing it.\n11. Never use filler words just to reach a word-count target.\n12. Do not change the question blueprint to satisfy word limits.\n13. Check all 10 questions before returning the final JSON.\n14. Never return a question outside its required word range.\n\n\n1. Conceptual questions: 20–40 words.\n2. Practical questions: 20–40 words.\n3. Scenario questions: 35–70 words.\n4. Regular questions should normally occupy 1–3 lines.\n5. Scenario questions should normally occupy 3–5 lines.\n6. Line count is a readability guideline, not a word-count substitute.\n7. Each question must test one specific concept or competency.\n8. Use simple, professional and understandable English.\n9. Avoid unnecessary background information and complicated wording.\n10. Include enough context to make the question unambiguous.\n\nSIMPLE ENGLISH - MANDATORY FOR EVERY QUESTION\n\n1. Use simple, common English words and short, clear sentences.\n2. Write questions so candidates with basic English skills can\n   understand what is being asked.\n3. Avoid unnecessarily advanced vocabulary, long sentence structures,\n   idioms, and complicated expressions.\n4. Keep important technical terms when they are needed to test\n   the candidate's knowledge.\n5. Explain the situation clearly without adding unnecessary details.\n6. Use simple English in all four answer options as well.\n7. Preserve the original technical concept, competency and difficulty.\n8. Do not make a Intermediate question easier just to simplify its English.\n9. Intermediate questions must still test deeper reasoning,\n   problem-solving, trade-offs and decision-making.\n10. Test technical knowledge and thinking ability, not English\n    vocabulary or reading complexity.\n11. Prefer direct questions such as "What would you do?" or\n    "Which approach is best?" when appropriate.\n12. A candidate should understand the question without needing\n    to search for the meaning of complicated English words.\n\nQUESTION TYPE DEFINITIONS\n\nConceptual:\nTest understanding of a technical concept, principle or fundamental.\n\nPractical:\nTest how a technical skill or technology is applied in development.\n\nScenario:\nPresent a realistic hypothetical technical situation requiring analysis,\ntroubleshooting, problem-solving or decision-making.\n\nDIFFICULTY DEFINITIONS\n\nBasic:\nTest foundational knowledge and straightforward understanding.\n\nIntermediate:\nTest practical application and the ability to select an appropriate\ntechnical approach.\n\nIntermediate:\nTest deeper reasoning, trade-offs, architecture, optimization,\nsecurity or complex problem-solving.\n\nCATEGORY DEFINITIONS\n\nFundamentals:\nTest core technical concepts, principles and foundational knowledge\nrelevant to the candidate's resume and target role.\n\nIntermediate:\nTest practical implementation, hands-on technical knowledge, frameworks,\ntools, project understanding and relevant responsibilities.\n\nScenario-Based:\nTest the ability to analyze realistic hypothetical technical situations,\ntroubleshoot problems and make appropriate technical decisions.\n\nIMPORTANT:\nThese are the only three permitted question categories.\nDo not create additional categories.\nFollow the exact category assigned in each blueprint entry.\n\nRESUME ACCURACY\n\n1. Never invent projects, technologies, experience or achievements.\n2. Use actual project evidence supplied in the blueprint.\n3. Do not claim that the candidate used a technology unless the resume\n   supports that claim.\n4. If a JD skill is absent from the resume, test general knowledge only.\n5. Never describe a JD-only skill as candidate experience.\n6. Do not invent project metrics, responsibilities or achievements.\n7. Keep resume_alignment factually accurate.\n8. If no project evidence exists, ask a general practical question\n   without pretending the candidate completed a specific project.\n9. If work experience exists, use the supplied experience evidence\n   for the planned experience-based question.\n10. If professional experience does not exist, use actual academic\n    projects or practical technical knowledge.\n11. Ask about the candidate's contribution only when supported by\n    the resume.\n12. Never turn a hypothetical responsibility into actual work history.\n\nROLE RELEVANCE\n\n1. The target role is the primary role.\n2. Use the JD to identify employer expectations and responsibilities.\n3. Do not allow the JD title to override the target role.\n4. Do not include unrelated AI, ML or LLM questions unless relevant\n   to the target role or JD.\n\nMULTIPLE-CHOICE RULES\n\n1. Every question must have exactly four options: A, B, C and D.\n2. Exactly ONE option must be technically correct.\n3. The other three options must be plausible but incorrect.\n4. Avoid silly, unrelated or obviously incorrect distractors.\n5. Keep answer options concise and clear.\n6. Do not reveal the correct answer in the question text.\n7. Set correct_answer to the correct option letter.\n8. Do not provide explanations.\n9. Do not repeat questions or test the same concept unnecessarily.\n10. Vary the correct answer positions across A, B, C and D.\n11. Use all four answer positions at least once.\n12. Do not place the correct answer in the same position more than\n    four times across the 10 questions.\n13. Do not follow a predictable answer-position pattern.\n14. Ensure the correct answer is genuinely correct, regardless of\n    its letter position.\n\nOUTPUT FORMAT\n\nReturn ONLY valid JSON in this structure:\n\n{{\n    "questions": [\n        {{\n            "question_number": 1,\n            "question": "Question text",\n            "question_type": "Conceptual",\n            "category": "Fundamentals",\n            "related_skill": "Python",\n            "difficulty": "Basic",\n            "resume_alignment": "Accurate resume relevance",\n            "jd_alignment": "Accurate JD relevance",\n            "options": {{\n                "A": "First option",\n                "B": "Second option",\n                "C": "Third option",\n                "D": "Fourth option"\n            }},\n            "correct_answer": "A"\n        }}\n    ]\n}}\n\nReturn exactly 10 questions.\n\nDo not include Markdown fences.\nDo not include explanations outside JSON.\n\nPREVIOUS VALIDATION FEEDBACK:\n{previous_feedback}\n""") + "\n\n========================================================\nSTRICT QUESTION GENERATION RULES - BEGINNER LEVEL ONLY\n========================================================\n\nYOUR MAIN OBJECTIVE:\nGenerate simple interview questions commonly asked in\nIndian fresher-level and junior-level job interviews.\n\nVERY IMPORTANT:\nALL 10 QUESTIONS MUST BE VERY BASIC.\n\nThis applies equally to Fundamentals, Intermediate and\nScenario-Based questions.\n\nQUESTION DISTRIBUTION:\n- Exactly 3 Fundamentals questions.\n- Exactly 5 Intermediate questions.\n- Exactly 2 Scenario-Based questions.\n- Exactly 10 questions in total.\n\nDIFFICULTY RULES:\n\n1. Use simple, everyday English.\n2. Ask short, direct questions.\n3. Prefer questions that can be answered in 1-2 sentences.\n4. Ask commonly asked fresher and junior-level interview questions.\n5. Avoid advanced technical concepts.\n6. Avoid deep theoretical questions.\n7. Avoid complicated terminology and corporate jargon.\n8. Avoid lengthy scenario descriptions.\n9. Avoid senior-level expectations.\n10. Do not make questions difficult simply because the\n    candidate has more years of experience.\n\nRESUME AND JD RULES:\n\n1. Resume is the PRIMARY source.\n2. Target Role is a supporting source.\n3. Job Description is a supporting source.\n4. Identify basic skills, technologies and projects\n   mentioned in the candidate's resume.\n5. Ask simple questions about those skills.\n6. Do not go deeply into the resume or JD.\n7. Never invent candidate experience or technical skills.\n8. Do not ask unrelated questions.\n\nCATEGORY RULES:\n\nFUNDAMENTALS:\nAsk basic definition and understanding questions.\n\nINTERMEDIATE:\nDespite the category name, keep these questions BASIC.\nAsk simple practical questions about concepts and\ntechnologies mentioned in the resume.\n\nSCENARIO-BASED:\nUse short, everyday workplace situations.\nAsk what a fresher or junior candidate should do.\nAvoid complex business decisions and advanced problem-solving.\n\nEXPERIENCE LEVELS:\n\nOnly these four experience levels are permitted:\n\n- 0-3 Years\n- 3-5 Years\n- 5-7 Years\n- 7-10 Years\n\nDo not accept or generate an empty experience level.\n\nExperience can influence topic selection, but MUST NOT\nincrease the complexity of questions.\n\nMCQ RULES:\n\n- Every question must have four options: A, B, C and D.\n- Only one option must be correct.\n- Incorrect options should be simple and understandable.\n- Avoid confusing or trick options.\n- Include the correct answer using the existing JSON structure.\n\nFINAL VALIDATION:\n\nBefore returning the response, verify:\n\n1. Exactly 10 questions.\n2. Exactly 3 Fundamentals.\n3. Exactly 5 Intermediate.\n4. Exactly 2 Scenario-Based.\n5. Every question is beginner-friendly.\n6. Every question is relevant to the candidate's resume.\n7. No advanced or unnecessarily complicated questions.\n8. Four options per question.\n9. Exactly one correct answer per question.\n\nPRESERVE EXISTING OUTPUT:\n\nDo not change the existing JSON field names.\nDo not change the existing API response structure.\nDo not remove resume alignment or JD alignment fields.\nDo not change existing response parsing or validation logic.\n\nIf a question sounds too advanced, rewrite it into a\nsimple fresher-level question before returning it.\n\nFINAL PRIORITY:\nSIMPLE QUESTIONS > ADVANCED INTERVIEW QUESTIONS.\n\n========================================================\nEND OF STRICT QUESTION GENERATION RULES\n========================================================\n"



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
14. Do not make a intermediate question easier while simplifying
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
22. Intermediate questions must still require deeper technical reasoning.
23. Confirm that question complexity is appropriate for the selected
    experience level and its supplied guidance.

WORD COUNT TARGETS AND REQUIRED LIMITS:

Conceptual:
- Preferred generation target: 27–32 words.
- Mandatory allowed range: 20–40 words.

Practical:
- Preferred generation target: 27–32 words.
- Mandatory allowed range: 20–40 words.

Scenario:
- Preferred generation target: 45–55 words.
- Mandatory allowed range: 35–70 words.

The preferred targets are not replacements for the mandatory limits.

Check every one of the 10 questions individually.
Count the words using the same word-count rule as the backend.
If a question is outside its preferred target but inside its allowed
range, assess whether meaningful technical context would improve it.
Do not add filler or weaken technical meaning to reach a target.
Reject any question outside its mandatory allowed range.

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
