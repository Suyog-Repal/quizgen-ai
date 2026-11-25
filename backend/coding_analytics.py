"""Coding performance summary built from real submissions and coding-quiz attempts (read by Cycle 4's analytics)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from backend.session_manager import SessionData
from models.coding_models import TOPICS
from models.quiz_models import QuizAttempt

MISTAKE_ADVICE = {
    "off_by_one": "Re-check loop bounds and index arithmetic (<, <=, n-1).",
    "missing_base_case": "Write the base case of a recursion first.",
    "wrong_loop_bounds": "Trace the first and last loop iteration by hand.",
    "unhandled_edge_case": "List edge cases (empty input, one element, duplicates, maximum size) before coding.",
    "inefficient_algorithm": "Estimate the time complexity against the constraints before choosing an approach.",
    "wrong_data_structure": "Match the data structure to the operations you need (lookup, order, min/max).",
    "incorrect_logic": "Work through the sample by hand and compare with what your code does.",
    "syntax_error": "Run a syntax check and read compiler messages from the first one.",
    "input_output_format": "Re-read the input and output format; print exactly what is asked.",
    "integer_overflow": "Use a wider integer type when sums or products can be large.",
    "uninitialized_variable": "Initialise every variable before use.",
    "infinite_loop": "Make sure each loop changes the variable in its condition.",
}


@dataclass
class TopicStat:
    attempted: int = 0  # distinct problems attempted
    completed: int = 0  # distinct problems completed (verified or AI-assessed)
    verified: int = 0  # subset of `completed` that was really executed and passed
    quiz_answered: int = 0
    quiz_correct: int = 0

    @property
    def success_pct(self) -> float | None:
        done = self.attempted + self.quiz_answered
        return round((self.completed + self.quiz_correct) / done * 100, 1) if done else None


@dataclass
class CodingSummary:
    submissions: int = 0
    problems_attempted: int = 0
    completed_verified: int = 0  # every test really executed and passed
    completed_ai: int = 0  # judged likely correct by AI review, NOT executed
    quiz_answered: int = 0
    quiz_correct: int = 0
    by_topic: dict[str, TopicStat] = field(default_factory=dict)
    by_difficulty: dict[str, TopicStat] = field(default_factory=dict)
    common_mistakes: list[tuple[str, int]] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    @property
    def problems_completed(self) -> int:
        return self.completed_verified + self.completed_ai

    @property
    def problem_success_pct(self) -> float | None:
        return round(self.problems_completed / self.problems_attempted * 100, 1) if self.problems_attempted else None

    @property
    def quiz_accuracy_pct(self) -> float | None:
        return round(self.quiz_correct / self.quiz_answered * 100, 1) if self.quiz_answered else None

    @property
    def has_data(self) -> bool:
        return bool(self.submissions or self.quiz_answered)


def coding_summary(sess: SessionData) -> CodingSummary:
    s = CodingSummary(submissions=len(sess.coding_progress))
    by_problem: dict[str, dict] = {}
    mistakes: Counter[str] = Counter()
    for rec in sess.coding_progress:
        cur = by_problem.setdefault(rec["problem_id"], {"topic": rec["topic"], "difficulty": rec["difficulty"], "verified": False, "ai": False})
        cur["verified"] |= bool(rec["completed"])
        cur["ai"] |= bool(rec["completed_ai"])
        mistakes.update(rec.get("mistakes") or [])
    for p in by_problem.values():
        s.problems_attempted += 1
        done = p["verified"] or p["ai"]
        s.completed_verified += p["verified"]
        s.completed_ai += (p["ai"] and not p["verified"])
        for table, key in ((s.by_topic, p["topic"]), (s.by_difficulty, p["difficulty"])):
            st = table.setdefault(key, TopicStat())
            st.attempted += 1
            st.completed += done
            st.verified += p["verified"]
    # coding quizzes: original attempts only, answered questions only (counting retries would double count)
    for a in sess.quiz_history:
        if isinstance(a, QuizAttempt) and a.result and a.quiz.config.domain == "coding" and a.quiz.round == 0:
            by_id = {q.id: q for q in a.quiz.questions}
            for it in a.result.items:
                if it.status == "unanswered":
                    continue
                q = by_id[it.question_id]
                s.quiz_answered += 1
                s.quiz_correct += it.status == "correct"
                for table, key in ((s.by_topic, q.topic), (s.by_difficulty, q.difficulty)):
                    st = table.setdefault(key, TopicStat())
                    st.quiz_answered += 1
                    st.quiz_correct += it.status == "correct"
    s.common_mistakes = mistakes.most_common(5)
    s.suggestions = _suggestions(s)
    return s


def _suggestions(s: CodingSummary) -> list[str]:
    if not s.has_data:
        return ["Start with a coding quiz or a problem on any topic; suggestions appear once you have results."]
    out: list[str] = []
    scored = [(t, st.success_pct) for t, st in s.by_topic.items() if st.success_pct is not None]
    weak = [t for t, pct in sorted(scored, key=lambda x: x[1]) if pct < 60][:2]
    if weak:
        out.append("Practise next: " + ", ".join(f"{t} ({s.by_topic[t].success_pct:.0f}% so far)" for t in weak))
    untouched = [t for t in TOPICS if t not in s.by_topic][:3]
    if untouched:
        out.append("Not tried yet: " + ", ".join(untouched))
    for tag, n in s.common_mistakes[:2]:
        if tag in MISTAKE_ADVICE:
            out.append(f"Recurring mistake ({tag.replace('_', ' ')}, {n}x): {MISTAKE_ADVICE[tag]}")
    easy = s.by_difficulty.get("Easy")
    if easy and easy.success_pct is not None and easy.success_pct >= 80 and (easy.attempted + easy.quiz_answered) >= 3:
        out.append("You are solid on Easy: move up to Medium.")
    return out or ["Keep going: no weak topics detected yet."]
