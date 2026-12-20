from threading import Lock
from typing import Dict, Any
from uuid import uuid4


class AnswerEvaluationService:
    """
    Temporary in-memory answer-key storage and assessment scoring.
    Correct answers remain on the backend until submission.
    """

    def __init__(self):
        self._assessments: Dict[str, Dict[str, Any]] = {}
        self._lock = Lock()

    def create_assessment(self, questions):
        assessment_id = str(uuid4())

        answer_key = {
            question.question_number: question.correct_answer
            for question in questions
        }

        if len(answer_key) != 10:
            raise ValueError("Exactly 10 questions are required.")

        with self._lock:
            self._assessments[assessment_id] = {
                "answer_key": answer_key,
                "result": None,
            }

        return assessment_id

    def evaluate(self, assessment_id, answers):
        with self._lock:
            assessment = self._assessments.get(assessment_id)

            if assessment is None:
                raise ValueError(
                    "Assessment not found. Please generate a new assessment."
                )

            # Return the same result if the candidate submits again.
            if assessment["result"] is not None:
                return assessment["result"]

            answer_key = assessment["answer_key"]

            submitted = {}
            for answer in answers:
                number = answer.get("question_number")
                selected = answer.get("selected_option")

                if not isinstance(number, int) or number not in range(1, 11):
                    raise ValueError("Invalid question number.")

                if number in submitted:
                    raise ValueError("Duplicate question answers are not allowed.")

                if selected not in ("A", "B", "C", "D", None):
                    raise ValueError("Invalid selected option.")

                submitted[number] = selected

            if len(submitted) != 10:
                raise ValueError("Please submit answers for all 10 questions.")

            results = []
            correct_count = 0
            incorrect_count = 0
            unanswered_count = 0

            for number in range(1, 11):
                selected = submitted.get(number)
                correct = answer_key[number]
                is_answered = selected is not None
                is_correct = is_answered and selected == correct

                if is_correct:
                    correct_count += 1
                elif is_answered:
                    incorrect_count += 1
                else:
                    unanswered_count += 1

                results.append({
                    "question_number": number,
                    "selected_answer": selected,
                    "correct_answer": correct,
                    "is_answered": is_answered,
                    "is_correct": is_correct,
                })

            result = {
                "assessment_id": assessment_id,
                "total_questions": 10,
                "correct_count": correct_count,
                "incorrect_count": incorrect_count,
                "unanswered_count": unanswered_count,
                "marks_obtained": correct_count,
                "total_marks": 10,
                "percentage": correct_count * 10,
                "question_results": results,
            }

            assessment["result"] = result
            return result


answer_evaluation_service = AnswerEvaluationService()
