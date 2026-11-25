"""Personalised feedback built only from the student's actual results (rule-based, no generated claims)."""
from __future__ import annotations

from dataclasses import dataclass, field

from models.quiz_models import Quiz, QuizResult

STRONG = 80.0
WEAK = 60.0
LEVELS = ["Easy", "Medium", "Hard"]
MIN_ANSWERED_FOR_ADVICE = 3
ADVANCE_AT = 85.0
STEP_DOWN_BELOW = 50.0


@dataclass
class TopicScore:
    topic: str
    correct: int
    answered: int
    total: int

    @property
    def pct(self) -> float:
        return round(self.correct / self.answered * 100, 1) if self.answered else 0.0


@dataclass
class Feedback:
    topics: list[TopicScore] = field(default_factory=list)
    strong: list[str] = field(default_factory=list)
    weak: list[str] = field(default_factory=list)
    not_attempted: list[str] = field(default_factory=list)
    next_difficulty: str = ""
    difficulty_reason: str = ""
    revise: list[str] = field(default_factory=list)  # concrete pointers: "file p.N · topic"
    suggestions: list[str] = field(default_factory=list)
    enough_data: bool = True


def topic_scores(result: QuizResult, quiz: Quiz) -> list[TopicScore]:
    by_id = {q.id: q for q in quiz.questions}
    acc: dict[str, list[int]] = {}
    for it in result.items:
        t = by_id[it.question_id].topic or "General"
        rec = acc.setdefault(t, [0, 0, 0])
        rec[2] += 1
        if it.status != "unanswered":
            rec[1] += 1
            rec[0] += it.status == "correct"
    return sorted((TopicScore(t, c, a, n) for t, (c, a, n) in acc.items()), key=lambda s: (s.answered == 0, s.pct, s.topic))


def _dominant_level(result: QuizResult, quiz: Quiz) -> str:
    counts = {lvl: 0 for lvl in LEVELS}
    by_id = {q.id: q for q in quiz.questions}
    for it in result.items:
        if it.status != "unanswered":
            counts[by_id[it.question_id].difficulty] += 1
    return max(LEVELS, key=lambda l: (counts[l], -LEVELS.index(l)))


def recommend_level(level: str, accuracy: float, answered: int) -> tuple[str, bool]:
    """Shared difficulty-progression rule: returns (next level, whether there was enough evidence to judge).

    Move up at 85%+, move down below 50%, and never change level on fewer than MIN_ANSWERED_FOR_ADVICE answers.
    """
    if answered < MIN_ANSWERED_FOR_ADVICE:
        return level, False
    i = LEVELS.index(level)
    if accuracy >= ADVANCE_AT:
        return LEVELS[min(i + 1, len(LEVELS) - 1)], True
    if accuracy < STEP_DOWN_BELOW:
        return LEVELS[max(i - 1, 0)], True
    return level, True


def build_feedback(result: QuizResult, quiz: Quiz) -> Feedback:
    fb = Feedback(topics=topic_scores(result, quiz))
    fb.strong = [t.topic for t in fb.topics if t.answered and t.pct >= STRONG]
    fb.weak = [t.topic for t in fb.topics if t.answered and t.pct < WEAK]
    fb.not_attempted = [t.topic for t in fb.topics if not t.answered]
    if result.answered == 0:
        fb.enough_data = False
        fb.difficulty_reason = "No questions were answered, so no recommendation can be made."
        fb.suggestions = ["Attempt the quiz again — feedback is based only on the questions you answer."]
        return fb

    # next difficulty: judged on answered questions, and only when there is enough evidence
    level = _dominant_level(result, quiz)
    acc = (result.correct / result.answered) * 100
    fb.next_difficulty, enough = recommend_level(level, acc, result.answered)
    if not enough:
        fb.enough_data = False
        fb.difficulty_reason = f"Only {result.answered} answered question(s) — too few to change level; stay at {level}."
    elif LEVELS.index(fb.next_difficulty) > LEVELS.index(level):
        fb.difficulty_reason = f"You got {acc:.0f}% of your answered {level} questions right — try {fb.next_difficulty}."
    elif acc >= ADVANCE_AT:
        fb.difficulty_reason = f"You got {acc:.0f}% right at Hard — keep practising Hard or take a timed Exam Simulation."
    elif fb.next_difficulty != level:
        fb.difficulty_reason = f"You got {acc:.0f}% right at {level} — build confidence with {fb.next_difficulty} questions first."
    else:
        fb.difficulty_reason = f"{acc:.0f}% at {level} — stay at this level and fix the mistakes below."

    # concrete revision pointers from the questions actually answered wrongly
    seen = set()
    by_id = {q.id: q for q in quiz.questions}
    for it in result.items:
        if it.status in ("incorrect", "partial"):
            q = by_id[it.question_id]
            where = (f"{q.source.file_name}, p.{q.source.page}" if q.source and q.source.page else
                     (q.source.file_name if q.source else "your notes"))
            key = (where, q.topic)
            if key not in seen:
                seen.add(key)
                fb.revise.append(f"{q.topic or 'General'} — see {where}")

    wrong = result.incorrect + result.partial
    if wrong:
        fb.suggestions.append(f"Use “Retry incorrect questions” to redo the {wrong} question(s) you missed.")
    if fb.weak:
        fb.suggestions.append(f"Practise {', '.join(fb.weak[:3])} with a new {fb.next_difficulty} quiz (“Practise weak topics”).")
    if fb.not_attempted:
        fb.suggestions.append(f"You skipped questions on {', '.join(fb.not_attempted[:3])}; these were not counted as weak.")
    if fb.strong and not fb.weak:
        fb.suggestions.append(f"Strong on {', '.join(fb.strong[:3])}. Try a {fb.next_difficulty} quiz to stretch yourself.")
    if not fb.suggestions:
        fb.suggestions.append("Nothing to fix in this quiz — try a new one on a different unit.")
    return fb
