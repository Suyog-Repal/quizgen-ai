"""Coding workspace lifecycle on a session, and the per-submission progress record used by analytics."""
from __future__ import annotations

import time

from backend.session_manager import SessionData
from models.coding_models import LANGUAGES, CodingEvaluation, CodingProblem, CodingWorkspace


def start_workspace(sess: SessionData, problem: CodingProblem) -> CodingWorkspace:
    lang = problem.language
    ws = CodingWorkspace(problem=problem, language=lang, drafts={lang: problem.starter_code.get(lang, "")})
    sess.current_problem = ws
    sess.activity.append({"text": f"Started coding challenge “{problem.title}” ({problem.topic}, {lang})", "when": time.strftime("%H:%M")})
    return ws


def current_workspace(sess: SessionData) -> CodingWorkspace | None:
    return sess.current_problem if isinstance(sess.current_problem, CodingWorkspace) else None


def available_languages(ws: CodingWorkspace) -> list[str]:
    """Problems offer all three languages; completion challenges are fixed to the language they were written in."""
    return LANGUAGES if ws.problem.kind == "problem" else [ws.problem.language]


def switch_language(ws: CodingWorkspace, new_lang: str, current_code: str) -> str:
    """Remember the code written so far, then return the draft (or starter template) for `new_lang`."""
    if new_lang not in available_languages(ws) or new_lang == ws.language:
        return current_code
    ws.drafts[ws.language] = current_code
    ws.language = new_lang
    return ws.drafts.get(new_lang) or ws.problem.starter_code.get(new_lang, "")


def reset_code(ws: CodingWorkspace) -> str:
    code = ws.problem.starter_code.get(ws.language, "")
    ws.drafts[ws.language] = code
    return code


def record_submission(sess: SessionData, ws: CodingWorkspace, ev: CodingEvaluation, code: str) -> dict:
    """Store the submission and unlock the reference solution. Returns the progress record."""
    ws.drafts[ws.language] = code
    ws.attempts += 1
    ws.last = ev
    ws.last_code = code
    ws.solution_unlocked = True
    p = ws.problem
    rec = {"problem_id": p.problem_id, "title": p.title, "kind": p.kind, "language": ws.language, "topic": p.topic,
           "difficulty": p.difficulty, "mode": ev.mode, "executed": ev.executed, "verdict": ev.verdict, "passed": ev.passed,
           "total": ev.total, "completed": ev.completed_verified, "completed_ai": ev.completed_ai,
           "mistakes": list(ev.ai.mistake_tags) if ev.ai else [], "attempt_no": ws.attempts, "when": time.strftime("%H:%M"),
           "ts": time.time()}
    sess.coding_progress.append(rec)
    state = ("completed (verified by execution)" if ev.completed_verified else
             "judged likely correct by AI review (not executed)" if ev.completed_ai else f"verdict: {ev.verdict}")
    sess.activity.append({"text": f"Submitted “{p.title}” — {state}", "when": rec["when"]})
    return rec
