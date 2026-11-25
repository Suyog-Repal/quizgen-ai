"""Quiz generation: select grounded context (RAG) -> prompt -> LLM -> validate -> repair (bounded)."""
from __future__ import annotations

import logging
import math
import time
from typing import Callable

from backend import prompt_manager
from backend.llm_loop import QuizGenerationError, run_validated  # noqa: F401  (re-exported)
from backend.quiz_reviewer import ReviewUnavailable, review_questions
from backend.quiz_validator import QuizValidationError, validate_quiz_payload
from backend.rag_pipeline import RAGPipeline
from backend.retriever import Scope, scope_chunks
from backend.session_manager import SessionData
from config import Settings, settings as default_settings
from models.quiz_models import Quiz, QuizConfig
from providers import get_provider
from providers.base_provider import BaseProvider, ProviderError

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]
MAX_QUESTIONS = 20


TYPE_INSTRUCTIONS = {
    "mcq": "All questions are multiple-choice (type \"mcq\") with exactly 4 options and one correct letter.",
    "true_false": "All questions are true/false statements (type \"true_false\"); correct_answer is True or False. Mix true and false answers.",
    "fill_blank": "All questions are fill-in-the-blank (type \"fill_blank\"); put ____ where the answer goes; the answer is a short term that appears in the source.",
    "short_answer": "All questions are short-answer (type \"short_answer\"); give a model answer and 2-5 key_points a correct answer must mention.",
    "mixed": "Use a mix of types: about half mcq, the rest spread across true_false, fill_blank and short_answer (use at least two types).",
}
DIFFICULTY_INSTRUCTIONS = {
    "Easy": "All questions Easy: recall of definitions and basic facts.",
    "Medium": "All questions Medium: understanding and application.",
    "Hard": "All questions Hard: multi-step reasoning, edge cases, comparison or analysis.",
    "Mixed": "Mix difficulties: roughly 30% Easy, 50% Medium, 20% Hard. Label each question's difficulty honestly.",
}


def _mode_instructions(cfg: QuizConfig) -> str:
    return {
        "Practice": "Practice quiz with clear, instructive explanations.",
        "Exam Simulation": "Formal exam style: concise, unambiguous wording and no hints in the question text.",
        "Topic-wise": f"Every question must focus on the topic '{cfg.topic or cfg.objective}'.",
        "Unit-wise": f"Spread the questions across the different topics of '{cfg.unit or cfg.objective}'.",
        "Revision": "Revision quiz: emphasise key definitions, formulas and commonly confused points.",
    }[cfg.mode]


class QuizGenerator:
    def __init__(self, rag: RAGPipeline, provider_factory: Callable[[str | None], BaseProvider] | None = None,
                 cfg: Settings | None = None, sleep: Callable[[float], None] = time.sleep):
        self.rag = rag
        self.cfg = cfg or default_settings
        self._provider = provider_factory or (lambda name: get_provider(name, self.cfg))
        self._sleep = sleep

    # ---------- request checks ----------
    def check_config(self, c: QuizConfig) -> None:
        if not 1 <= c.n_questions <= MAX_QUESTIONS:
            raise QuizGenerationError(f"Choose between 1 and {MAX_QUESTIONS} questions.")
        if c.mode == "Topic-wise" and not (c.topic or c.objective):
            raise QuizGenerationError("Topic-wise mode needs a topic (or a learning objective naming one).")
        if c.mode == "Unit-wise" and not (c.unit or c.objective):
            raise QuizGenerationError("Unit-wise mode needs a unit (or a learning objective naming one).")
        if not c.grounded and not (c.subject or c.topic or c.objective):
            raise QuizGenerationError("Enter a subject, topic or learning objective for a general-knowledge quiz.")

    # ---------- context ----------
    def _grounded_context(self, sess: SessionData, c: QuizConfig):
        store = self.rag.store(sess)
        if len(store) == 0:
            raise QuizGenerationError("No study material is indexed yet. Upload a PDF or add a syllabus unit in "
                                      "“My Study Material”, or switch to general-knowledge mode.")
        scope = Scope(c.material_doc_id, c.unit, c.topic)
        k = min(12, max(self.cfg.top_k, math.ceil(c.n_questions / 2)))
        try:
            results = (self.rag.retrieve(sess, c.objective, scope, k) if c.objective.strip()
                       else scope_chunks(store, scope, k))
        except ProviderError as exc:
            raise QuizGenerationError(exc.user_message) from exc
        if not results:
            raise QuizGenerationError("No indexed material matches the selected document, unit and topic.")
        context, refs = self.rag.context(results)
        chunks = {r.label: results[i].chunk for i, r in enumerate(refs)}
        sources = {r.label: r for r in refs}
        return context, sources, chunks

    def generate(self, sess: SessionData, c: QuizConfig, progress: Progress = lambda f, d="": None) -> Quiz:
        self.check_config(c)
        progress(0.05, "Selecting study material")
        if c.grounded:
            context, sources, chunks = self._grounded_context(sess, c)
        else:
            context, sources, chunks = "(No source material: use well-established, textbook-level knowledge.)", {}, {}
        syllabus_only = bool(chunks) and all(ch.source_type == "syllabus" for ch in chunks.values())
        if not c.grounded:
            grounding = "No source material was supplied. Use accurate, standard textbook knowledge and do not cite sources."
        elif syllabus_only:
            grounding = ("The source material below is only a syllabus topic list, not full text. Write accurate questions on the "
                         "standard, well-established content of the listed topics and cite the topic's source label.")
        else:
            grounding = ("Every question must be answerable from the source material alone. Do not use outside facts. "
                         "Cite the supporting source label for each question.")
        scope_text = ", ".join(x for x in (c.unit, c.topic) if x) or "all provided material"
        system = prompt_manager.load_prompt("master_prompt")
        prompt = prompt_manager.render(
            "quiz_generation", n=c.n_questions, subject=c.subject or "(from the material)", scope=scope_text,
            mode_instructions=_mode_instructions(c), objective=c.objective or "(none)", profile=sess.profile.to_prompt_text(),
            type_instructions=TYPE_INSTRUCTIONS[c.question_type], difficulty_instructions=DIFFICULTY_INSTRUCTIONS[c.difficulty],
            grounding_instructions=grounding, context=context,
            source_rule=("one of the given labels such as \"S1\"" if c.grounded else "an empty string"))
        try:
            provider = self._provider(c.provider or None)
        except ProviderError as exc:
            raise QuizGenerationError(exc.user_message) from exc

        max_tokens = min(8000, 700 * c.n_questions + 1000)
        state = {"status": "passed" if self.cfg.quiz_review else "off", "issues": False, "warnings": []}

        def validate(raw: str, last: bool):
            questions = validate_quiz_payload(raw, n=c.n_questions, sources=sources, chunks=chunks, grounded=c.grounded,
                                              want_type=c.question_type, want_difficulty=c.difficulty)
            if not self.cfg.quiz_review:
                return questions
            by_label = {r.chunk_id: ch for r, ch in zip(sources.values(), chunks.values())}
            chunk_of = {q.id: by_label.get(q.source.chunk_id) if q.source else None for q in questions}
            try:
                problems = review_questions(provider, questions, chunk_of)
            except ReviewUnavailable:
                state["status"] = "skipped"
                state["warnings"] = ["The AI consistency review was unavailable; only automatic checks were applied."]
                return questions
            flagged = {qid: p for qid, p in problems.items() if p}
            if not flagged:
                state["status"] = "repaired" if state["issues"] else "passed"
                return questions
            state["issues"] = True
            if last:  # out of repair attempts: do not show what the reviewer flagged
                kept = [q for q in questions if q.id not in flagged]
                if kept:
                    state["status"] = "filtered"
                    state["warnings"] = [f"{len(flagged)} question(s) were removed because the AI consistency review found a "
                                         "possible problem; this quiz has fewer questions than requested."]
                    return kept
            raise QuizValidationError([f"Question {qid[1:]}: " + "; ".join(p) for qid, p in flagged.items()])

        questions = run_validated(provider, prompt, system, validate, n=c.n_questions, max_tokens=max_tokens,
                                  attempts=1 + max(0, self.cfg.max_llm_retries), noun="quiz", sleep=self._sleep, progress=progress)
        progress(1.0, "Done")
        title = " – ".join(x for x in (c.subject, c.topic or c.unit) if x) or "Practice quiz"
        return Quiz(title=title, config=c, questions=questions, provider=provider.name, model=provider.model,
                    syllabus_only=syllabus_only, review_status=state["status"], warnings=state["warnings"])
