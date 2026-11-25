"""Generation of coding quizzes (MCQ / output prediction / debugging) and coding problems (full problem / code completion)."""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from backend import prompt_manager
from backend.code_sandbox import Sandbox, get_sandbox
from backend.coding_validator import validate_coding_quiz_payload, validate_problem_payload
from backend.llm_loop import QuizGenerationError, call_llm, run_validated
from backend.quiz_evaluator import normalize_output
from backend.quiz_generator import DIFFICULTY_INSTRUCTIONS
from backend.quiz_reviewer import ReviewUnavailable, review_questions
from backend.quiz_validator import QuizValidationError, parse_json
from backend.session_manager import SessionData
from config import Settings, settings as default_settings
from models.coding_models import BLANK, LANG_KEY, LANGUAGES, TOPICS, CodingProblem
from models.quiz_models import Question, Quiz, QuizConfig
from providers import get_provider
from providers.base_provider import BaseProvider, ProviderError

log = logging.getLogger(__name__)
MAX_CODING_QUESTIONS = 12
SANDBOX_RUN_S = 5.0

KIND_INSTRUCTIONS = {
    "programming_mcq": "programming multiple-choice questions about {topic} in {language} (syntax, semantics, complexity, library behaviour). "
                       "subtype programming_mcq; a code snippet is optional.",
    "output_prediction": "output-prediction questions. Each shows a COMPLETE deterministic {language} program (Python: a script; C++: a full program "
                         "with main; Java: a full program with `public class Main`) and asks what it prints. subtype output_prediction.",
    "debugging": "debugging questions. Each shows {language} code containing exactly ONE bug and asks, as a 4-option multiple choice, which change "
                 "fixes it or what the bug is. subtype debugging.",
    "mixed": "a mix of programming_mcq, output_prediction and debugging questions (at least two kinds). Output-prediction programs must be "
             "complete and deterministic.",
}


class CodingGenerator:
    def __init__(self, provider_factory: Callable[[str | None], BaseProvider] | None = None, sandbox: Sandbox | None | str = "auto",
                 cfg: Settings | None = None, sleep: Callable[[float], None] = time.sleep):
        self.cfg = cfg or default_settings
        self._provider = provider_factory or (lambda name: get_provider(name, self.cfg))
        self.sandbox = get_sandbox(self.cfg) if sandbox == "auto" else sandbox
        self._sleep = sleep

    # ------------------------------------------------------------------ helpers
    def _can_execute(self, language: str) -> bool:
        return self.sandbox is not None and self.sandbox.available(LANG_KEY[language])

    def _trace(self, provider: BaseProvider, items: list[dict]) -> dict[str, str]:
        """Independent hand-trace by the model (no execution). Returns {id: output}; raises ReviewUnavailable on failure."""
        prompt = prompt_manager.render("coding_verify", items=json.dumps(items, ensure_ascii=False))
        try:
            raw = call_llm(provider, prompt, "You are a careful program tracer. Output JSON only.", min(4000, 400 * len(items) + 800),
                           self._sleep, temperature=0)
            data = parse_json(raw, key="traces")
        except (ProviderError, QuizValidationError) as exc:
            raise ReviewUnavailable(str(exc)) from exc
        return {str(t.get("id")): str(t.get("output", "")) for t in data["traces"] if isinstance(t, dict)}

    def _run(self, language: str, code: str, stdin: str):
        return self.sandbox.run(LANG_KEY[language], code, stdin, SANDBOX_RUN_S)

    # ------------------------------------------------------------------ coding quiz
    def generate_quiz(self, sess: SessionData, c: QuizConfig, progress: Callable[[float, str], None] = lambda f, d="": None) -> Quiz:
        language, topic = c.language, c.topic
        if language not in LANGUAGES:
            raise QuizGenerationError(f"Choose a language: {', '.join(LANGUAGES)}.")
        if topic not in TOPICS:
            raise QuizGenerationError("Choose a coding topic.")
        if not 1 <= c.n_questions <= MAX_CODING_QUESTIONS:
            raise QuizGenerationError(f"Choose between 1 and {MAX_CODING_QUESTIONS} questions.")
        kind = c.coding_kind or "programming_mcq"
        try:
            provider = self._provider(c.provider or None)
        except ProviderError as exc:
            raise QuizGenerationError(exc.user_message) from exc
        progress(0.05, "Preparing")
        prompt = prompt_manager.render(
            "coding_quiz_generation", n=c.n_questions, language=language, topic=topic,
            kind_instructions=KIND_INSTRUCTIONS[kind].format(topic=topic, language=language),
            difficulty_instructions=DIFFICULTY_INSTRUCTIONS[c.difficulty], profile=sess.profile.to_prompt_text())
        system = prompt_manager.load_prompt("coding_master_prompt")
        state = {"status": "passed" if self.cfg.quiz_review else "off", "issues": False, "warnings": []}

        def validate(raw: str, last: bool) -> list[Question]:
            qs = validate_coding_quiz_payload(raw, n=c.n_questions, language=language, topic=topic, difficulty=c.difficulty, kind=kind)
            problems: dict[str, list[str]] = {q.id: [] for q in qs}
            outputs = [q for q in qs if q.type == "output"]
            if outputs:  # verify the keyed output independently: real execution when possible, otherwise an AI hand-trace
                if self._can_execute(language):
                    for q in outputs:
                        res = self._run(language, q.code, "")
                        if res.error or res.compile_error or res.timed_out:
                            problems[q.id].append("the program does not run cleanly in the sandbox; provide a complete working program")
                        elif normalize_output(res.stdout) != normalize_output(q.correct_answer):
                            problems[q.id].append(f"actual program output is {res.stdout.strip()[:80]!r} but the key says {q.correct_answer[:80]!r}")
                else:
                    try:
                        traced = self._trace(provider, [{"id": q.id, "language": language, "program": q.code, "stdin": ""} for q in outputs])
                        for q in outputs:
                            if q.id in traced and normalize_output(traced[q.id]) != normalize_output(q.correct_answer):
                                problems[q.id].append(f"an independent trace of the program gives {traced[q.id][:80]!r} but the key says "
                                                      f"{q.correct_answer[:80]!r}")
                    except ReviewUnavailable:
                        state["warnings"].append("Output keys could not be independently traced; only structural checks were applied.")
            if self.cfg.quiz_review:
                try:
                    for qid, probs in review_questions(provider, qs, {}).items():
                        problems[qid].extend(probs)
                except ReviewUnavailable:
                    state["status"] = "skipped"
                    state["warnings"].append("The AI consistency review was unavailable; only automatic checks were applied.")
            flagged = {qid: p for qid, p in problems.items() if p}
            if not flagged:
                if state["status"] == "passed" and state["issues"]:
                    state["status"] = "repaired"
                return qs
            state["issues"] = True
            if last:
                kept = [q for q in qs if q.id not in flagged]
                if kept:
                    state["status"] = "filtered"
                    state["warnings"].append(f"{len(flagged)} question(s) were removed because verification found a possible problem.")
                    return kept
            raise QuizValidationError([f"Question {qid[1:]}: " + "; ".join(p) for qid, p in flagged.items()])

        qs = run_validated(provider, prompt, system, validate, n=c.n_questions, max_tokens=min(8000, 800 * c.n_questions + 1200),
                           attempts=1 + max(0, self.cfg.max_llm_retries), noun="coding quiz", sleep=self._sleep, progress=progress)
        progress(1.0, "Done")
        title = f"{language} · {topic}"
        return Quiz(title=title, config=c, questions=qs, provider=provider.name, model=provider.model, review_status=state["status"],
                    warnings=state["warnings"])

    # ------------------------------------------------------------------ problems & completion
    def generate_problem(self, sess: SessionData, kind: str, language: str, topic: str, difficulty: str, provider_name: str = "",
                         progress: Callable[[float, str], None] = lambda f, d="": None) -> CodingProblem:
        if kind not in ("problem", "completion"):
            raise QuizGenerationError("Choose a programming problem or a code-completion challenge.")
        if language not in LANGUAGES or topic not in TOPICS or difficulty not in ("Easy", "Medium", "Hard"):
            raise QuizGenerationError("Choose a language, a topic and a difficulty.")
        try:
            provider = self._provider(provider_name or None)
        except ProviderError as exc:
            raise QuizGenerationError(exc.user_message) from exc
        if kind == "problem":
            kind_name, specific = "programming problem", "Standard input / output problem solvable in any of Python, C++ or Java."
            extra = ('"starter_code": {"python": "template reading stdin", "cpp": "template with main", '
                     '"java": "template with `public class Main` and main"}')
        else:
            kind_name = "code-completion challenge"
            specific = (f"A short, almost complete {language} program (stdin -> stdout) where ONE key line or expression is replaced by the "
                        f"marker {BLANK}. The student must supply the missing code. The program must be correct once the marker is filled in.")
            extra = f'"code": "program with exactly one {BLANK}", "accepted_completions": ["the missing code", "an equivalent alternative"]'
        prompt = prompt_manager.render(
            "coding_problem_generation", kind_name=kind_name, language=language, topic=topic,
            difficulty_instructions=DIFFICULTY_INSTRUCTIONS[difficulty], profile=sess.profile.to_prompt_text(),
            kind_specific=specific, extra_fields=extra)
        system = prompt_manager.load_prompt("coding_master_prompt")
        state = {"verification": "unverified", "warnings": []}

        def validate(raw: str, last: bool) -> CodingProblem:
            prob = validate_problem_payload(raw, kind=kind, language=language, topic=topic, difficulty=difficulty)
            if self._can_execute(language):  # authoritative: run the reference solution against every test
                bad = []
                for i, t in enumerate(prob.tests, 1):
                    res = self._run(language, prob.solution, t.input)
                    if res.error or res.compile_error or res.timed_out or normalize_output(res.stdout) != normalize_output(t.expected_output):
                        bad.append(f"the reference solution does not produce the expected output for test {i} when executed")
                if bad:
                    raise QuizValidationError(bad[:5])
                state["verification"] = "executed"
            else:  # no execution: independent hand-trace of the solution on a few tests (advisory)
                sample = prob.tests[:3]
                try:
                    traced = self._trace(provider, [{"id": f"t{i}", "language": language, "program": prob.solution, "stdin": t.input}
                                                    for i, t in enumerate(sample)])
                    bad = [f"an independent trace of the reference solution gives {traced[f't{i}'][:60]!r} for test {i + 1} but the expected "
                           f"output is {t.expected_output[:60]!r}" for i, t in enumerate(sample)
                           if f"t{i}" in traced and normalize_output(traced[f"t{i}"]) != normalize_output(t.expected_output)]
                    if bad and not last:
                        raise QuizValidationError(bad)
                    state["verification"] = "unverified" if bad else "ai_traced"
                    if bad:
                        state["warnings"].append("The sample outputs could not be confirmed by an independent trace; treat them with care.")
                except ReviewUnavailable:
                    state["warnings"].append("The expected outputs could not be independently verified.")
            return prob

        prob = run_validated(provider, prompt, system, validate, n=1, max_tokens=7000, attempts=1 + max(0, self.cfg.max_llm_retries),
                             noun="coding challenge", sleep=self._sleep, progress=progress)
        prob.verification, prob.warnings = state["verification"], state["warnings"]
        prob.provider, prob.model = provider.name, provider.model
        progress(1.0, "Done")
        return prob
