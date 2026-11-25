"""Builds sessions with real submitted attempts and code submissions (no model calls), for analytics and assistant tests."""
from backend import quiz_session as qs
from backend.coding_session import record_submission, start_workspace
from models.coding_models import CodingEvaluation, CodingProblem, AIReview, IOCase
from models.quiz_models import Question, Quiz, QuizConfig

RIGHT, WRONG = "A", "B"


def question(qid, topic="Arrays", difficulty="Easy", text=None, source=None, **kw):
    return Question(id=qid, type="mcq", question=text or f"Which statement about {topic} is true ({qid})?",
                    options=["Right one", "Wrong one", "Other", "Another"], correct_answer=RIGHT,
                    explanation=f"The first option describes {topic} correctly.", difficulty=difficulty, topic=topic, source=source, **kw)


def take_quiz(sess, spec, *, subject="Data Structures", title=None, at=1000.0, domain="academic", language="", sources=None):
    """spec: list of (topic, difficulty, answer) where answer is RIGHT, WRONG or None (skipped)."""
    questions = [question(f"q{i}", t, d, source=(sources or {}).get(f"q{i}")) for i, (t, d, _) in enumerate(spec, 1)]
    quiz = Quiz(title=title or f"{subject} quiz at {int(at)}", questions=questions,
                config=QuizConfig(subject=subject, domain=domain, language=language, n_questions=len(questions)))
    attempt = qs.start_attempt(sess, quiz, now=at)
    for q, (_, _, answer) in zip(questions, spec):
        if answer:
            qs.save_answer(sess, attempt, q.id, answer, now=at + 1)
    qs.submit(sess, attempt, now=at + 30)
    return attempt


def problem(title="Double it", topic="Arrays", difficulty="Easy", pid=None):
    kw = {"problem_id": pid} if pid else {}
    return CodingProblem(kind="problem", language="Python", title=title, statement="Read n and print twice its value.",
                         difficulty=difficulty, topic=topic, tests=[IOCase(input="2", expected_output="4", hidden=False),
                                                                     IOCase(input="7777", expected_output="15554")],
                         solution="value = int(input())\nresult = value * 2\n# SECRET-REFERENCE\nif result:\n    pass\nprint(result)",
                         starter_code={"Python": "value = int(input())\n"}, **kw)


def submit_code(sess, outcome="failed", code="print(1)", mistakes=(), **kw):
    """outcome: 'verified' (executed, all pass), 'ai' (not executed, judged likely correct), 'failed' (not completed)."""
    p = problem(**kw)
    ws = start_workspace(sess, p)
    executed = outcome == "verified"
    ev = CodingEvaluation(mode="sandbox" if executed else "ai_review", executed=executed, total=2, passed=2 if executed else 0,
                          verdict={"verified": "passed", "ai": "likely_correct", "failed": "likely_incorrect"}[outcome],
                          completed_verified=executed, completed_ai=outcome == "ai",
                          ai=AIReview(mistake_tags=list(mistakes)) if mistakes else None)
    record_submission(sess, ws, ev, code)
    return ws
