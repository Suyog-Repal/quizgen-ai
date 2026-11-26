"""Performance analytics computed only from this session's real quiz attempts and code submissions.

Counting rules (shown to the student too):
  * Headline numbers and charts use ORIGINAL quiz attempts only, so a retried question is never counted twice.
  * Retry rounds are reported separately (improvement, questions fixed on retry).
  * Accuracy = fully correct / answered. Skipped questions are not evidence of weakness.
  * Quiz score = marks obtained / total marks.
Nothing here calls a model or the network, and nothing is estimated when there is no data (values are None).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from backend.coding_analytics import CodingSummary, coding_summary
from backend.feedback import ADVANCE_AT, LEVELS, STRONG, WEAK, recommend_level
from backend.quiz_retry import Improvement, attempt_chain, improvement, latest_statuses
from backend.session_manager import SessionData
from models.coding_models import TOPICS
from models.quiz_models import Quiz, QuizAttempt, QuestionResult

MIN_TREND_ATTEMPTS = 2  # a "trend" needs at least this many original quizzes
MIN_TOPIC_ANSWERED = 2  # a topic is not called strong or weak on less evidence than this
TOPIC_CHANGE_POINTS = 10.0  # accuracy change (percentage points) that counts as improved / declined
SCORE_STEADY_POINTS = 3.0
MISSED = ("incorrect", "partial")

STATUS_LABELS = {"strong": "Strong", "weak": "Weak", "revise": "Needs revision", "insufficient": "Not enough data"}


def _pct(part: float, whole: float) -> float | None:
    return round(part / whole * 100, 1) if whole else None


def submitted_attempts(sess: SessionData) -> list[QuizAttempt]:
    """Every submitted attempt (originals and retries), oldest first."""
    found = [a for a in sess.quiz_history if isinstance(a, QuizAttempt) and a.submitted and a.result]
    return sorted(found, key=lambda a: a.result.submitted_at)


def original_attempts(sess: SessionData) -> list[QuizAttempt]:
    return [a for a in submitted_attempts(sess) if a.quiz.round == 0]


def subject_label(quiz: Quiz) -> str:
    c = quiz.config
    if c.domain == "coding":  # coding quiz subjects are "language topic"; group them by language
        return f"Programming ({c.language})" if c.language else "Programming"
    return " ".join(c.subject.split()) or "Subject not specified"


@dataclass
class Tally:
    correct: int = 0
    partial: int = 0
    incorrect: int = 0
    unanswered: int = 0
    marks: float = 0
    marks_total: int = 0

    def add(self, it: QuestionResult) -> None:
        setattr(self, it.status, getattr(self, it.status) + 1)
        self.marks += it.marks_awarded
        self.marks_total += it.marks_total

    @property
    def answered(self) -> int:
        return self.correct + self.partial + self.incorrect

    @property
    def total(self) -> int:
        return self.answered + self.unanswered

    @property
    def accuracy(self) -> float | None:
        return _pct(self.correct, self.answered)

    @property
    def score_pct(self) -> float | None:
        return _pct(self.marks, self.marks_total)


def _tally(items) -> Tally:
    t = Tally()
    for it in items:
        t.add(it)
    return t


@dataclass
class AttemptRow:
    number: int  # 1-based position among attempts of the same kind (originals / retries)
    submitted_at: float
    title: str
    subject: str
    domain: str
    kind: str
    round: int
    quiz_id: str
    root_quiz_id: str
    mode: str
    difficulty: str
    provider: str
    total_questions: int
    tally: Tally
    time_taken_s: float
    ai_graded: int
    auto_submitted: bool
    cumulative_accuracy: float | None = None  # originals only: running accuracy up to and including this quiz


def attempt_rows(sess: SessionData) -> list[AttemptRow]:
    rows: list[AttemptRow] = []
    counts = {"original": 0, "retry": 0}
    correct = answered = 0
    for a in submitted_attempts(sess):
        q, r = a.quiz, a.result
        kind = "original" if q.round == 0 else "retry"
        counts[kind] += 1
        t = _tally(r.items)
        row = AttemptRow(counts[kind], r.submitted_at, q.title, subject_label(q), q.config.domain, kind, q.round, q.quiz_id,
                         q.root_quiz_id, q.config.mode, q.config.difficulty, q.provider, r.total_questions, t, r.time_taken_s,
                         r.ai_graded, r.auto_submitted)
        if kind == "original":
            correct, answered = correct + t.correct, answered + t.answered
            row.cumulative_accuracy = _pct(correct, answered)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- grouped performance (original attempts only)
def _grouped(sess: SessionData, key) -> dict[str, Tally]:
    """key(quiz, question) -> label. Labels are grouped case-insensitively; the first spelling seen is displayed."""
    names: dict[str, str] = {}
    out: dict[str, Tally] = {}
    for a in original_attempts(sess):
        by_id = {q.id: q for q in a.quiz.questions}
        for it in a.result.items:
            label = " ".join(str(key(a.quiz, by_id[it.question_id])).split())
            shown = names.setdefault(label.lower(), label)
            out.setdefault(shown, Tally()).add(it)
    return out


def subject_performance(sess: SessionData) -> dict[str, Tally]:
    return _grouped(sess, lambda quiz, q: subject_label(quiz))


def topic_performance(sess: SessionData) -> dict[str, Tally]:
    return _grouped(sess, lambda quiz, q: q.topic.strip() or "General")


def difficulty_performance(sess: SessionData) -> dict[str, Tally]:
    found = _grouped(sess, lambda quiz, q: q.difficulty)
    return {lvl: found[lvl] for lvl in LEVELS if lvl in found}


# ---------------------------------------------------------------- overview
@dataclass
class Trend:
    latest: float
    earlier_average: float
    first: float
    quizzes: int

    @property
    def delta(self) -> float:
        return round(self.latest - self.earlier_average, 1)

    @property
    def direction(self) -> str:
        if abs(self.delta) <= SCORE_STEADY_POINTS:
            return "steady"
        return "up" if self.delta > 0 else "down"


def score_trend(rows: list[AttemptRow]) -> Trend | None:
    """Latest original quiz score against the average of the earlier ones. None with fewer than two quizzes."""
    scores = [r.tally.score_pct for r in rows if r.kind == "original" and r.tally.score_pct is not None]
    if len(scores) < MIN_TREND_ATTEMPTS:
        return None
    earlier = scores[:-1]
    return Trend(scores[-1], round(sum(earlier) / len(earlier), 1), scores[0], len(scores))


@dataclass
class Overview:
    original_quizzes: int = 0
    academic_quizzes: int = 0
    coding_quizzes: int = 0
    retry_rounds: int = 0
    totals: Tally = field(default_factory=Tally)  # original attempts
    retry_answered: int = 0
    average_score: float | None = None  # mean of the per-quiz percentages
    trend: Trend | None = None
    coding: CodingSummary = field(default_factory=CodingSummary)

    @property
    def practice_sessions(self) -> int:
        """Submitted quiz attempts (including retries) plus code submissions."""
        return self.original_quizzes + self.retry_rounds + self.coding.submissions

    @property
    def has_data(self) -> bool:
        return bool(self.original_quizzes or self.retry_rounds or self.coding.submissions)


def overview(sess: SessionData) -> Overview:
    rows = attempt_rows(sess)
    originals = [r for r in rows if r.kind == "original"]
    o = Overview(original_quizzes=len(originals), retry_rounds=len(rows) - len(originals), coding=coding_summary(sess))
    o.coding_quizzes = sum(r.domain == "coding" for r in originals)
    o.academic_quizzes = o.original_quizzes - o.coding_quizzes
    o.totals = _tally(it for a in original_attempts(sess) for it in a.result.items)
    o.retry_answered = sum(r.tally.answered for r in rows if r.kind == "retry")
    scores = [r.tally.score_pct for r in originals if r.tally.score_pct is not None]
    o.average_score = round(sum(scores) / len(scores), 1) if scores else None
    o.trend = score_trend(rows)
    return o


@dataclass
class RetryFamily:
    title: str
    improvement: Improvement


def retry_families(sess: SessionData) -> list[RetryFamily]:
    """One entry per original quiz that has at least one submitted retry."""
    history = submitted_attempts(sess)
    out = []
    for a in history:
        if a.quiz.round == 0:
            imp = improvement(history, a.quiz.root_quiz_id)
            if imp:
                out.append(RetryFamily(a.quiz.title, imp))
    return out


# ---------------------------------------------------------------- topic analysis
@dataclass
class TopicReport:
    topic: str
    quiz: Tally = field(default_factory=Tally)
    coding_attempted: int = 0  # distinct coding problems
    coding_verified: int = 0
    coding_ai: int = 0  # judged likely correct by AI review, not executed
    unresolved: int = 0  # questions whose latest attempt is still wrong or partial
    fixed_on_retry: int = 0
    change: float | None = None  # latest quiz on this topic vs earlier ones, percentage points
    status: str = "insufficient"

    @property
    def coding_completed(self) -> int:
        return self.coding_verified + self.coding_ai

    @property
    def evidence(self) -> int:
        return self.quiz.answered + self.coding_attempted

    @property
    def success_pct(self) -> float | None:
        return _pct(self.quiz.correct + self.coding_completed, self.evidence)

    @property
    def improved(self) -> bool:
        return self.change is not None and self.change >= TOPIC_CHANGE_POINTS

    @property
    def declined(self) -> bool:
        return self.change is not None and self.change <= -TOPIC_CHANGE_POINTS


def _classify(t: TopicReport) -> str:
    pct, enough = t.success_pct, t.evidence >= MIN_TOPIC_ANSWERED
    if enough and pct < WEAK:
        return "weak"
    if enough and pct >= STRONG:
        return "strong"
    if enough or t.unresolved or t.coding_attempted > t.coding_completed:
        return "revise"
    return "insufficient"


def topic_analysis(sess: SessionData) -> list[TopicReport]:
    """Per-topic evidence from quizzes and coding problems, weakest first."""
    reports: dict[str, TopicReport] = {}

    def get(name: str) -> TopicReport:
        name = " ".join((name or "").split()) or "General"
        return reports.setdefault(name.lower(), TopicReport(name))

    history = submitted_attempts(sess)
    per_quiz: dict[str, list[Tally]] = {}  # topic -> one tally per original quiz that has answered questions on it
    for a in original_attempts(sess):
        by_id = {q.id: q for q in a.quiz.questions}
        here: dict[str, Tally] = {}
        for it in a.result.items:
            rep = get(by_id[it.question_id].topic)
            rep.quiz.add(it)
            here.setdefault(rep.topic.lower(), Tally()).add(it)
        for key, t in here.items():
            if t.answered:
                per_quiz.setdefault(key, []).append(t)
        # unresolved / fixed use the latest result of each question across its retry chain
        latest = latest_statuses(attempt_chain(history, a.quiz.root_quiz_id))
        for it in a.result.items:
            status = latest[it.question_id][0]
            if status in MISSED:
                get(by_id[it.question_id].topic).unresolved += 1
            elif status == "correct" and it.status in MISSED:
                get(by_id[it.question_id].topic).fixed_on_retry += 1
    for key, tallies in per_quiz.items():
        if len(tallies) >= 2:
            earlier = tallies[:-1]
            before = _pct(sum(t.correct for t in earlier), sum(t.answered for t in earlier))
            reports[key].change = round(tallies[-1].accuracy - before, 1)
    for name, st in coding_summary(sess).by_topic.items():
        if st.attempted:
            rep = get(name)
            rep.coding_attempted += st.attempted
            rep.coding_verified += st.verified
            rep.coding_ai += st.completed - st.verified
    for rep in reports.values():
        rep.status = _classify(rep)
    return sorted(reports.values(), key=lambda r: (r.success_pct is None, r.success_pct or 0, -r.evidence, r.topic.lower()))


@dataclass
class MissedQuestion:
    question: str
    topic: str
    times: int
    source: str


@dataclass
class Mistakes:
    topics: list[tuple[str, int]] = field(default_factory=list)  # topics answered wrongly 2+ times (all attempts)
    questions: list[MissedQuestion] = field(default_factory=list)  # the same question missed 2+ times
    coding: list[tuple[str, int]] = field(default_factory=list)  # mistake tags from AI code reviews


def frequent_mistakes(sess: SessionData, limit: int = 5) -> Mistakes:
    topics: dict[str, list] = {}  # lower -> [display, count]
    questions: dict[tuple[str, str], MissedQuestion] = {}
    for a in submitted_attempts(sess):  # repeated misses on retries are exactly what we want to see here
        by_id = {q.id: q for q in a.quiz.questions}
        for it in a.result.items:
            if it.status not in MISSED:
                continue
            q = by_id[it.question_id]
            name = " ".join(q.topic.split()) or "General"
            topics.setdefault(name.lower(), [name, 0])[1] += 1
            where = ""
            if q.source:
                where = q.source.file_name + (f", p.{q.source.page}" if q.source.page else "")
            rec = questions.setdefault((a.quiz.root_quiz_id, q.id), MissedQuestion(q.question, name, 0, where))
            rec.times += 1
    return Mistakes(
        topics=sorted(((n, c) for n, c in topics.values() if c >= 2), key=lambda x: (-x[1], x[0]))[:limit],
        questions=sorted((m for m in questions.values() if m.times >= 2), key=lambda m: -m.times)[:limit],
        coding=coding_summary(sess).common_mistakes[:limit])


# ---------------------------------------------------------------- learning progress
@dataclass
class Recommendation:
    topic: str
    reason: str


def _material_topics(sess: SessionData) -> list[str]:
    """Topics present in the student's indexed material and syllabus."""
    store = sess.indexes.get("store")
    names = [c.topic for c in store.chunks] if store is not None else []
    names += [t for u in sess.syllabus for t in u.topics]
    seen: dict[str, str] = {}
    for n in names:
        if n.strip():
            seen.setdefault(n.strip().lower(), n.strip())
    return list(seen.values())


def next_topics(sess: SessionData, limit: int = 6) -> list[Recommendation]:
    """Weak topics first, then ones to revise, then material the student has not practised yet."""
    reports = topic_analysis(sess)
    out: list[Recommendation] = []
    for status, why in (("weak", "weak"), ("revise", "needs revision")):
        for r in reports:
            if r.status == status:
                detail = f"{r.success_pct:.0f}% success on {r.evidence} item(s)" if r.success_pct is not None else "unresolved mistakes"
                out.append(Recommendation(r.topic, f"{why.capitalize()}: {detail}"))
    practised = {r.topic.lower() for r in reports if r.evidence}
    used = {r.topic.lower() for r in out}
    fresh = [t for t in _material_topics(sess) if t.lower() not in practised | used]
    out += [Recommendation(t, "In your study material, not practised yet") for t in fresh[:3]]
    coding = coding_summary(sess)
    if coding.has_data:
        untried = [t for t in TOPICS if t.lower() not in practised | {r.topic.lower() for r in out}]
        out += [Recommendation(t, "Coding topic not tried yet") for t in untried[:2]]
    return out[:limit]


@dataclass
class LevelProgress:
    level: str
    correct: int
    answered: int
    state: str  # not_tried | building | practising | struggling | ready

    @property
    def accuracy(self) -> float | None:
        return _pct(self.correct, self.answered)


@dataclass
class Progression:
    levels: list[LevelProgress]
    suggested: str = ""
    reason: str = ""


def _progression(counts: dict[str, tuple[int, int]], unit: str) -> Progression:
    levels = []
    for lvl in LEVELS:
        correct, n = counts.get(lvl, (0, 0))
        if not n:
            state = "not_tried"
        else:
            nxt, enough = recommend_level(lvl, correct / n * 100, n)
            if not enough:
                state = "building"
            elif correct / n * 100 >= ADVANCE_AT:
                state = "ready"
            else:
                state = "struggling" if LEVELS.index(nxt) < LEVELS.index(lvl) else "practising"
        levels.append(LevelProgress(lvl, correct, n, state))
    tried = [l for l in levels if l.answered]
    if not tried:
        return Progression(levels, "", f"No {unit} results yet.")
    judged = [l for l in tried if l.state != "building"]
    if not judged:
        l = tried[-1]
        return Progression(levels, l.level, f"Only {l.answered} {unit} at {l.level} so far; answer a few more before changing level.")
    top = judged[-1]  # the hardest level with enough evidence
    nxt, _ = recommend_level(top.level, top.accuracy, top.answered)
    verb = "move up to" if LEVELS.index(nxt) > LEVELS.index(top.level) else (
        "step back to" if LEVELS.index(nxt) < LEVELS.index(top.level) else "stay at")
    return Progression(levels, nxt, f"{top.accuracy:.0f}% on {top.answered} {unit} at {top.level}: {verb} {nxt}.")


def quiz_progression(sess: SessionData) -> Progression:
    return _progression({k: (t.correct, t.answered) for k, t in difficulty_performance(sess).items()}, "quiz question(s)")


def coding_progression(sess: SessionData) -> Progression:
    table = coding_summary(sess).by_difficulty
    return _progression({k: (s.completed + s.quiz_correct, s.attempted + s.quiz_answered) for k, s in table.items()},
                        "coding item(s)")
