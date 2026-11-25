from __future__ import annotations

import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field

from models.document_models import SourceRef

QType = Literal["mcq", "true_false", "fill_blank", "short_answer", "output"]
Difficulty = Literal["Easy", "Medium", "Hard"]
Mode = Literal["Practice", "Exam Simulation", "Topic-wise", "Unit-wise", "Revision"]

def fmt_marks(x: float) -> str:
    """2.0 -> '2', 1.5 -> '1.5' (half marks can occur with AI-assisted partial credit)."""
    return str(int(x)) if float(x).is_integer() else f"{x:g}"


QTYPE_LABELS = {"mcq": "Multiple choice", "true_false": "True / False", "fill_blank": "Fill in the blank",
                "short_answer": "Short answer", "output": "Predict the output"}
# UI label -> internal request value
QTYPE_CHOICES = [("MCQ", "mcq"), ("True / False", "true_false"), ("Fill in the Blanks", "fill_blank"),
                 ("Short Answer", "short_answer"), ("Mixed", "mixed")]
DEFAULT_MARKS = {"mcq": 1, "true_false": 1, "fill_blank": 1, "short_answer": 2, "output": 1}


class Question(BaseModel):
    id: str
    type: QType
    question: str
    options: list[str] = Field(default_factory=list)  # MCQ only, exactly 4, no letter prefixes
    correct_answer: str  # MCQ: "A".."D"; T/F: "True"/"False"; fill: primary answer; short: model answer
    accepted_answers: list[str] = Field(default_factory=list)  # fill-in-the-blank alternatives
    key_points: list[str] = Field(default_factory=list)  # short answer: keywords/phrases used for scoring
    explanation: str
    difficulty: Difficulty
    topic: str = ""
    unit: str = ""
    marks: int = 1
    source: SourceRef | None = None
    # coding questions
    code: str = ""  # snippet shown with the question
    language: str = ""
    subtype: str = ""  # programming_mcq | output_prediction | debugging


class QuizConfig(BaseModel):
    subject: str = ""
    material_doc_id: str = ""  # "" = all indexed material
    unit: str = ""
    topic: str = ""
    n_questions: int = 5
    difficulty: Literal["Easy", "Medium", "Hard", "Mixed"] = "Mixed"
    question_type: Literal["mcq", "true_false", "fill_blank", "short_answer", "mixed"] = "mcq"
    time_limit_min: int = 0  # 0 = untimed
    objective: str = ""
    mode: Mode = "Practice"
    grounded: bool = True  # True: questions must come from retrieved material
    provider: str = ""  # "" = configured default
    domain: Literal["academic", "coding"] = "academic"
    language: str = ""  # coding quizzes
    coding_kind: Literal["", "programming_mcq", "output_prediction", "debugging", "mixed"] = ""


class Quiz(BaseModel):
    quiz_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    title: str
    config: QuizConfig
    questions: list[Question]
    provider: str = ""
    model: str = ""
    syllabus_only: bool = False  # sources were topic lists, not source text
    created_at: float = Field(default_factory=time.time)
    root_quiz_id: str = ""  # id of the original quiz (retries share their original's root)
    round: int = 0  # 0 = original attempt, 1.. = retry rounds
    review_status: Literal["off", "passed", "repaired", "filtered", "skipped"] = "off"
    warnings: list[str] = Field(default_factory=list)

    def model_post_init(self, _ctx) -> None:
        if not self.root_quiz_id:
            self.root_quiz_id = self.quiz_id

    @property
    def total_marks(self) -> int:
        return sum(q.marks for q in self.questions)


class QuestionResult(BaseModel):
    question_id: str
    user_answer: str = ""
    status: Literal["correct", "partial", "incorrect", "unanswered"]
    marks_awarded: float = 0
    marks_total: int = 1
    matched_points: list[str] = Field(default_factory=list)  # short answers: which key points matched
    method: Literal["exact", "keyword", "ai"] = "exact"  # how it was scored: exact = deterministic rule, ai = approximate
    feedback: str = ""  # AI-assisted grading comment (method == "ai") or an unavailability note


class QuizResult(BaseModel):
    quiz_id: str
    title: str
    total_questions: int
    answered: int
    correct: int
    incorrect: int
    unanswered: int
    partial: int = 0
    total_marks: int
    marks_obtained: float
    accuracy: float  # correct / total_questions * 100
    time_taken_s: float
    auto_submitted: bool = False
    items: list[QuestionResult]
    topic_stats: dict[str, tuple[int, int]] = Field(default_factory=dict)  # topic -> (correct, total)
    difficulty_stats: dict[str, tuple[int, int]] = Field(default_factory=dict)
    weak_topics: list[str] = Field(default_factory=list)
    submitted_at: float = Field(default_factory=time.time)
    kind: Literal["original", "retry"] = "original"
    round: int = 0
    root_quiz_id: str = ""
    domain: Literal["academic", "coding"] = "academic"
    ai_graded: int = 0  # number of answers scored with AI assistance (approximate)


class QuizAttempt(BaseModel):
    """Server-side state of the quiz a student is taking. Never serialised to the browser as-is."""
    quiz: Quiz
    answers: dict[str, str] = Field(default_factory=dict)
    marked: list[str] = Field(default_factory=list)
    index: int = 0
    view_mode: Literal["single", "all"] = "single"
    started_at: float = Field(default_factory=time.time)
    time_limit_s: int = 0
    submitted: bool = False
    result: QuizResult | None = None
