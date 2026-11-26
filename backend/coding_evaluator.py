"""Evaluation of a student's code.

Security rules enforced here:
  * Student code is never executed in this process: no exec/eval/compile/import of it, no host subprocess. The only way it can run
    is through an isolated Sandbox (Docker). Static analysis only *parses* it (ast.parse never runs code).
  * A test is reported "passed" only if a sandbox really executed it. Without a sandbox every test is "not_run" and the
    verdict comes from AI review, which is labelled as such.
"""
from __future__ import annotations

import ast
import json
import logging
import re
import time
from typing import Callable

from pydantic import ValidationError

from backend import prompt_manager
from backend.code_sandbox import MAX_CODE_CHARS, Sandbox
from backend.llm_loop import call_llm
from backend.quiz_evaluator import normalize_output
from backend.quiz_validator import QuizValidationError
from models.coding_models import (BLANK, LANG_KEY, MISTAKE_TAGS, AIReview, CodingEvaluation, CodingProblem, StaticReport,
                                  TestOutcome)
from providers.base_provider import BaseProvider, ProviderError

log = logging.getLogger(__name__)
RUN_TIMEOUT_S = 5.0

_RISKY_PY_CALLS = {"eval", "exec", "compile", "open", "__import__", "breakpoint"}
_RISKY_PY_MODULES = {"os", "sys.modules", "subprocess", "socket", "shutil", "ctypes", "requests", "urllib", "http", "multiprocessing", "pathlib"}
_RISKY_CPP = [r"\bsystem\s*\(", r"\bfork\s*\(", r"\bexec[lv]p?e?\s*\(", r"<fstream>", r"\bsocket\s*\(", r"\bpopen\s*\("]
_RISKY_JAVA = [r"Runtime\s*\.\s*getRuntime", r"ProcessBuilder", r"java\.net\.", r"java\.io\.File", r"System\s*\.\s*exit"]


# ------------------------------------------------------------------ static analysis (parsing only)
def _loop_depth(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        d = depth + 1 if isinstance(child, (ast.For, ast.While, ast.AsyncFor)) else depth
        best = max(best, _loop_depth(child, d))
    return best


def _analyse_python(code: str) -> StaticReport:
    rep = StaticReport()
    try:
        tree = ast.parse(code)  # parse only: this never executes the code
    except SyntaxError as exc:
        rep.syntax_ok, rep.syntax_error = False, f"line {exc.lineno}: {exc.msg}"
        return rep
    rep.syntax_ok = True
    depth = _loop_depth(tree)
    if depth >= 2:
        rep.signals.append(f"nested loops (depth {depth}) — time is often O(n^{depth}) unless the loops are bounded")
    elif depth == 1:
        rep.signals.append("single loop level — often linear time")
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for name, fn in funcs.items():
        if any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == name for c in ast.walk(fn)):
            rep.signals.append(f"recursive function '{name}'")
            has_base = any(isinstance(n, ast.If) and any(isinstance(m, ast.Return) for m in ast.walk(n)) for n in ast.walk(fn))
            if not has_base:
                rep.issues.append(f"'{name}' calls itself but no `if … return` base case was found")
    if any(isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id == "sorted") or
                                         (isinstance(n.func, ast.Attribute) and n.func.attr == "sort")) for n in ast.walk(tree)):
        rep.signals.append("uses sorting — at least O(n log n)")
    if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("input", "print") for n in ast.walk(tree)) \
            and "sys.stdin" not in code:
        rep.issues.append("the program neither reads input nor prints output")
    elif not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print" for n in ast.walk(tree)):
        rep.issues.append("no print() call found — the program must print its answer")
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _RISKY_PY_CALLS:
            rep.risky.append(f"call to {n.func.id}() (blocked in the sandbox)")
        if isinstance(n, ast.Import):
            rep.risky += [f"import {a.name} (blocked in the sandbox)" for a in n.names if a.name.split(".")[0] in _RISKY_PY_MODULES]
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] in _RISKY_PY_MODULES:
            rep.risky.append(f"import from {n.module} (blocked in the sandbox)")
    return rep


def _strip_c_like(code: str) -> str:
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", code, flags=re.S)
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', code)


def _analyse_c_like(code: str, language: str) -> StaticReport:
    rep = StaticReport()
    stripped = _strip_c_like(code)
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for i, ch in enumerate(stripped):
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                rep.syntax_ok, rep.syntax_error = False, f"unbalanced '{ch}' near character {i}"
                return rep
    if stack:
        rep.syntax_ok, rep.syntax_error = False, f"unclosed '{stack[-1]}'"
        return rep
    rep.syntax_ok = None  # brackets balance, but without a compiler we cannot confirm the syntax is valid
    if language == "C++" and not re.search(r"\bmain\s*\(", stripped):
        rep.issues.append("no main() function found")
    if language == "Java" and not re.search(r"class\s+Main\b", stripped):
        rep.issues.append("no `public class Main` found (the program is run as Main)")
    if language == "Java" and not re.search(r"static\s+void\s+main\s*\(", stripped):
        rep.issues.append("no `public static void main(String[] args)` found")
    # nested loop depth by brace tracking
    depth = best = 0
    stack_loops: list[bool] = []
    for tok in re.finditer(r"\b(for|while)\b|\{|\}", stripped):
        t = tok.group(0)
        if t in ("for", "while"):
            stack_loops.append(True)
            depth += 1
            best = max(best, depth)
        elif t == "}" and stack_loops:
            stack_loops.pop()
            depth = max(0, depth - 1)
    if best >= 2:
        rep.signals.append(f"nested loops (up to ~{best} levels) — time is often O(n^{best}) unless the loops are bounded")
    patterns = _RISKY_CPP if language == "C++" else _RISKY_JAVA
    rep.risky = [f"use of {m.group(0).strip('(')} (blocked in the sandbox)" for p in patterns for m in [re.search(p, stripped)] if m]
    return rep


def static_analysis(language: str, code: str) -> StaticReport:
    """Heuristic checks computed by parsing only. These are hints, not proof of correctness."""
    return _analyse_python(code) if language == "Python" else _analyse_c_like(code, language)


# ------------------------------------------------------------------ evaluator
def normalize_code(code: str) -> str:
    return re.sub(r"\s+", "", re.sub(r"#[^\n]*|//[^\n]*", "", code))


class CodingEvaluator:
    def __init__(self, provider_factory: Callable[[str | None], BaseProvider] | None = None, sandbox: Sandbox | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self._provider = provider_factory
        self.sandbox = sandbox
        self._sleep = sleep

    # --- individual stages
    def _execute(self, problem: CodingProblem, language: str, code: str) -> list[TestOutcome]:
        out = []
        for i, t in enumerate(problem.tests, 1):
            res = self.sandbox.run(LANG_KEY[language], code, t.input, RUN_TIMEOUT_S)
            show = not t.hidden
            base = dict(index=i, hidden=t.hidden, time_s=round(res.duration_s, 2))
            if res.error:
                out.append(TestOutcome(**base, status="error", detail="The sandbox could not run this test."))
            elif res.timed_out:
                out.append(TestOutcome(**base, status="timeout", detail=f"Exceeded the {RUN_TIMEOUT_S:.0f}s time limit."))
            elif res.compile_error:
                out.append(TestOutcome(**base, status="error", detail="Compilation failed:\n" + res.stderr.strip()[:800]))
            elif res.exit_code not in (0, None):
                # error output can echo the input, so it is shown for sample tests only
                detail = "Runtime error:\n" + res.stderr.strip()[-600:] if show else "Runtime error on a hidden test."
                out.append(TestOutcome(**base, status="error", detail=detail))
            elif normalize_output(res.stdout) == normalize_output(t.expected_output):
                out.append(TestOutcome(**base, status="passed", actual=res.stdout.strip()[:300] if show else "",
                                       expected=t.expected_output[:300] if show else ""))
            else:
                out.append(TestOutcome(**base, status="failed", actual=res.stdout.strip()[:300] if show else "",
                                       expected=t.expected_output[:300] if show else "",
                                       detail="" if show else "Output did not match the expected output (hidden test)."))
        return out

    def _ai_review(self, problem: CodingProblem, language: str, code: str, static: StaticReport) -> tuple[AIReview | None, str]:
        if self._provider is None:
            return None, "AI review is not configured."
        # only sample tests: the review is shown to the student, so it must never see (and quote) hidden ones
        visible = [t for t in problem.tests if not t.hidden][:6]
        tests = "\n".join(f"{i}. stdin={t.input!r} => stdout={t.expected_output!r}" for i, t in enumerate(visible, 1)) or "(none)"
        static_txt = json.dumps({"syntax_error": static.syntax_error, "issues": static.issues, "signals": static.signals}, ensure_ascii=False)
        try:
            provider = self._provider(None)
            prompt = prompt_manager.render(
                "evaluation_prompt", title=problem.title, difficulty=problem.difficulty, topic=problem.topic, statement=problem.statement,
                input_format=problem.input_format, output_format=problem.output_format, constraints=problem.constraints, language=language,
                solution=problem.solution, tests=tests, code=code, static=static_txt, tags=", ".join(MISTAKE_TAGS))
            raw = call_llm(provider, prompt, "You are a careful code reviewer. Output JSON only.", 2500, self._sleep, temperature=0.2)
            data = json.loads(raw[raw.find("{"):raw.rfind("}") + 1], strict=False)
            data["mistake_tags"] = [t if t in MISTAKE_TAGS else "other" for t in (data.get("mistake_tags") or [])][:4]
            for k in ("logic_issues", "edge_cases_missed", "suggestions"):
                data[k] = [str(x)[:300] for x in (data.get(k) or [])][:6]
            return AIReview(**{k: v for k, v in data.items() if k in AIReview.model_fields}), ""
        except (ProviderError, ValueError, ValidationError, QuizValidationError, TypeError) as exc:
            log.warning("AI code review unavailable: %r", exc)
            return None, getattr(exc, "user_message", "The AI review was unavailable.")

    # --- main entry
    def evaluate(self, problem: CodingProblem, language: str, code: str) -> CodingEvaluation:
        code = (code or "").replace("\r\n", "\n")
        if not code.strip():
            raise ValueError("Write some code before submitting.")
        if len(code) > MAX_CODE_CHARS:
            raise ValueError(f"Your code is longer than {MAX_CODE_CHARS} characters.")
        if problem.kind == "completion" and BLANK in code:
            raise ValueError(f"Replace the {BLANK} marker with your code before submitting.")
        static = static_analysis(language, code)
        exact = problem.kind == "completion" and any(
            normalize_code(code) == normalize_code(problem.starter_code.get(problem.language, "").replace(BLANK, a))
            for a in problem.accepted_completions)
        can_run = (self.sandbox is not None and self.sandbox.available(LANG_KEY[language]) and static.syntax_ok is not False)
        notes: list[str] = []

        if can_run:
            tests = self._execute(problem, language, code)
            passed = sum(t.status == "passed" for t in tests)
            all_ok = passed == len(tests)
            verdict = "passed" if all_ok else ("error" if any(t.status == "error" for t in tests) and passed == 0 else "failed")
            ai, ai_note = self._ai_review(problem, language, code, static)
            return CodingEvaluation(mode="sandbox", executed=True, tests=tests, passed=passed, total=len(tests), verdict=verdict,
                                    completed_verified=all_ok, static=static, ai=ai, ai_note=ai_note, exact_match=exact,
                                    notes=["Tests were executed in an isolated sandbox."])

        # ---- no execution: nothing is reported as passed
        tests = [TestOutcome(index=i, hidden=t.hidden, status="not_run") for i, t in enumerate(problem.tests, 1)]
        if static.syntax_ok is False:
            notes.append("Code was not executed. A syntax problem was found by static analysis; fix it first.")
            ai, ai_note = None, ""
            return CodingEvaluation(mode="ai_review", executed=False, tests=tests, total=len(tests), verdict="error", static=static,
                                    ai=ai, ai_note=ai_note, exact_match=exact, notes=notes)
        notes.append("Code was NOT executed — no isolated sandbox is available on this server. The result below is static analysis plus "
                     "an AI review, which can be wrong. No test case has been run.")
        ai, ai_note = self._ai_review(problem, language, code, static)
        if exact:
            verdict, done = "matches_reference", True
            notes.append("Your completion matches a reference completion after whitespace normalisation (text comparison, not execution).")
        elif ai is not None:
            verdict, done = ai.verdict, ai.verdict == "likely_correct" and not static.issues
        else:
            verdict, done = "uncertain", False
        return CodingEvaluation(mode="ai_review", executed=False, tests=tests, total=len(tests), verdict=verdict, completed_ai=done,
                                static=static, ai=ai, ai_note=ai_note, exact_match=exact, notes=notes)
