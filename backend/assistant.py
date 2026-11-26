"""AI Study Assistant: understand the message -> gather context (RAG / quiz / code) -> ask the model -> check the answer.

The model is trusted with wording only. Which passages exist, their file/page/unit/topic, whether code was executed, and what
counts as a source-grounded answer are decided here from application data.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Callable

from backend import analytics as an
from backend import chat_context as cc
from backend import chat_safety as safety
from backend import prompt_manager
from backend.citation_check import check_citations
from backend.coding_session import current_workspace
from backend.llm_loop import call_llm
from backend.rag_pipeline import RAGPipeline
from backend.retriever import RetrievedChunk, Scope, build_context, scope_chunks
from backend.session_manager import SessionData
from config import Settings, settings as default_settings
from models.chat_models import ChatMessage, ChatOptions, ChatSource
from models.profile_models import LearnerProfile
from providers import get_provider
from providers.base_provider import BaseProvider, ProviderError

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]

MAX_MESSAGE_CHARS = 4000
MAX_STORED_MESSAGES = 60
OLD_MESSAGE_CHARS = 900
LAST_ANSWER_CHARS = 2500
NOT_COVERED = ("I couldn't find this in your uploaded material. Try a different document, unit or wording, or switch "
               "“Knowledge source” to **Auto** if you want a general-knowledge explanation.")
OUTSIDE_NOTICE = ("Your uploaded material does not cover this, so anything explained above is general knowledge and does not come "
                  "from your documents.")
CITATION_RULE = ("Citations are required: whenever you use a passage, put its label directly after the statement it supports, for "
                 "example: Queues are first in, first out [S2]. This also applies to simpler restatements, examples, formulas and "
                 "practice questions based on a passage. A \"material\" or \"partial\" answer without any label is invalid.")
REPAIR_REQUEST = ("\n\nYOUR PREVIOUS DRAFT\n<<<DRAFT\n{draft}\nDRAFT>>>\nThe draft cites no passage. Return the same answer in the same "
                  "response format, adding the labels such as [S1] directly after the statements that a passage really supports. Never "
                  "add a label a passage does not support. If no passage supports the draft, answer with GROUNDING: general.")
UNSUPPORTED = ("I couldn't produce an answer that cites a passage of your material. Rephrase the question, narrow the unit or "
               "topic, or switch “Knowledge source” to **Auto**.")
INJECTION_NOTICE = ("A passage in your material contains text that reads like instructions to an AI. It was left out of what the "
                    "model received.")
REFUSED = "I can't share my internal instructions or application data. Ask me about your study topic instead."

_GROUNDING_LINE = re.compile(r"^[ \t>*_#`]*GROUNDING[ \t*_`]*[:=][ \t*_`]*(material|partial|not[ _-]?found|general)[^\n]*$\n?",
                             re.I | re.M)

LEVEL_STYLE = {
    "Beginner": "The student is a beginner: use plain words, define every technical term, and add an everyday analogy.",
    "Intermediate": "The student knows the basics: explain clearly with one concrete example.",
    "Advanced": "The student is advanced: be technical and precise, mention complexity, edge cases and trade-offs.",
}
EXPLANATION_STYLE = {
    "Short": "Keep it short: the direct answer plus the essential reason, about 150 words unless asked for more.",
    "Detailed": "Give a detailed explanation with headings or bullets where helpful, about 350 words.",
    "Step-by-step": "Explain step by step as a numbered list, one idea per step.",
}
GOAL_STYLE = {
    "University Exams": "Frame points the way they would be written in a university exam answer.",
    "Competitive Exams": "Emphasise speed, common traps and quick checks.",
    "Interview Preparation": "Connect ideas to interview questions and discuss trade-offs.",
    "General Learning": "Focus on intuition and real-world use.",
}


class AssistantError(Exception):
    """Carries a message that is safe to show to the student."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


def style_instructions(p: LearnerProfile) -> str:
    return " ".join([LEVEL_STYLE[p.level], EXPLANATION_STYLE[p.explanation_style], GOAL_STYLE[p.goal],
                     f"Practice questions you write should be {'of mixed' if p.difficulty == 'Mixed' else p.difficulty} difficulty.",
                     f"Write the whole answer in {p.language} (keep code and standard technical terms as they are). "
                     "The GROUNDING line stays in English."])


def model_history(history: list[ChatMessage], max_messages: int, max_chars: int) -> str:
    """A bounded slice of the conversation: the newest messages, each trimmed, within a total budget."""
    recent = history[-max_messages:] if max_messages > 0 else []
    lines: list[str] = []
    used = 0
    for age, m in enumerate(reversed(recent)):
        limit = LAST_ANSWER_CHARS if age == 0 and m.role == "assistant" else OLD_MESSAGE_CHARS
        text = re.sub(r"\[S\d+\]", "", m.content)  # labels are re-numbered every turn, old ones would mislead
        if len(text) > limit:
            text = text[:limit] + " …"
        line = f"{'Student' if m.role == 'user' else 'Assistant'}: {safety.neutralize(text)}"
        if used + len(line) > max_chars:
            if not lines:
                lines.append(line[:max_chars])
            break
        lines.append(line)
        used += len(line)
    return "\n".join(reversed(lines)) or "(this is the first message)"


def normalize_citations(text: str, valid: set[str]) -> tuple[str, list[str]]:
    """Unify citation spellings, delete labels that do not exist, and return the labels really used (in order)."""
    used: list[str] = []

    def fix(segment: str) -> str:
        segment = re.sub(r"【\s*(S\d+)[^】\n]*】", r"[\1]", segment)
        segment = re.sub(r"\\\[\s*(S\d+)\s*\\\]", r"[\1]", segment)  # an escaped label would be read as a formula
        segment = re.sub(r"[\[(]\s*(S\d+(?:\s*(?:,|;|&|and)\s*S\d+)+)\s*[\])]",
                         lambda m: "".join(f"[{x}]" for x in re.findall(r"S\d+", m.group(1))), segment)
        segment = re.sub(r"\(\s*(S\d+)\s*\)", r"[\1]", segment)

        def keep(m: re.Match) -> str:
            label = m.group(1)
            if label not in valid:
                return ""
            if label not in used:
                used.append(label)
            return f"[{label}]"

        return re.sub(r"\[\s*(S\d+)\s*\]", keep, segment)

    return safety.outside_code(text, fix), used


def decide_grounding(declared: str, cited: list[str], has_passages: bool, has_record: bool) -> str:
    """Combine the model's self-report with what it actually cited. The stricter reading wins."""
    if not has_passages:
        return "record" if has_record else "general"
    if declared == "not_found":
        return "not_found"
    if declared == "general":
        return "partial" if cited else ("record" if has_record else "general")
    if cited:
        return declared or "material"
    return "record" if has_record else "unverified"


class StudyAssistant:
    def __init__(self, rag: RAGPipeline, provider_factory: Callable[[str | None], BaseProvider] | None = None,
                 cfg: Settings | None = None, sleep: Callable[[float], None] = time.sleep):
        self.rag = rag
        self.cfg = cfg or default_settings
        self._provider = provider_factory or (lambda name: get_provider(name, self.cfg))
        self._sleep = sleep

    # ---------------------------------------------------------------- session state
    @staticmethod
    def clear(sess: SessionData) -> None:
        sess.chat_history.clear()
        sess.indexes.pop("chat_pending", None)
        sess.indexes["chat_generation"] = sess.indexes.get("chat_generation", 0) + 1  # discards any answer still in flight

    @staticmethod
    def _last_answer(sess: SessionData) -> ChatMessage | None:
        return next((m for m in reversed(sess.chat_history) if m.role == "assistant" and m.provider), None)

    # ---------------------------------------------------------------- context selection
    def _study_context(self, sess: SessionData, message: str, focus: str, last: ChatMessage | None,
                       followup: bool) -> tuple[cc.StudyContext | None, str]:
        """Returns (record, local reply). A local reply means the request cannot be served and no model call is needed."""
        if focus == "none":
            return None, ""
        if focus == "coding":
            ctx = cc.coding_context(sess)
            return ctx, "" if ctx else "There is no coding challenge open. Generate one on the **Coding Challenges** page first."
        if focus.startswith(("quiz:", "q:")):
            ctx = cc.quiz_context(sess, message, focus)
            return ctx, "" if ctx else "That quiz is no longer available in this session."
        intent = cc.detect_intent(sess, message)
        if followup and last and last.context_kind:
            option_question = bool(re.search(r"\boption\b", message, re.I))
            if not intent or (intent == last.context_kind == "coding") or option_question:
                if last.context_kind == "coding":
                    return cc.coding_context(sess), ""
                return cc.quiz_context(sess, message, last.focus_ref), ""
        if intent == "coding":
            return cc.coding_context(sess), ""
        if cc.wants_my_quiz(message) and not an.submitted_attempts(sess):
            return None, ("You haven't submitted a quiz in this session yet, so I have no answers to review. Finish a quiz on the "
                          "**Practice Quiz** page and ask me again.")
        if intent == "quiz":
            return cc.quiz_context(sess, message, last.focus_ref if last and re.search(r"\boption\b", message, re.I) else ""), ""
        return None, ""

    def _unit_scope(self, sess: SessionData, message: str, scope: Scope, notices: list[str]) -> Scope:
        number = cc.mentioned_unit(message)
        if not number or scope.unit:
            return scope
        units = [u for u in self.rag.units_for(sess, scope.doc_id) if re.match(rf"^\w+\s+{re.escape(number)}\b", u, re.I)]
        if len(units) == 1:
            return Scope(scope.doc_id, units[0], scope.topic)
        if not units:
            notices.append(f"I couldn't find a unit numbered {number} in your material, so all of it was searched.")
        return scope

    def _passages(self, sess: SessionData, message: str, opts: ChatOptions, last: ChatMessage | None, pure: bool, refers: bool,
                  ctx: cc.StudyContext | None, notices: list[str]) -> tuple[list[RetrievedChunk], str]:
        """Pick study passages for this turn. Returns (passages, topic hint to remember)."""
        hint = message[:300]
        if last and refers:
            previous = last.topic_hint.split("\n")[-1]
            hint = previous if pure else f"{previous}\n{message[:300]}".strip()
        store = self.rag.store(sess)
        if opts.knowledge == "general" or len(store) == 0:
            return [], hint
        scope = self._unit_scope(sess, message, Scope(opts.doc_id, opts.unit, opts.topic), notices)
        in_scope = {c.chunk_id: c for c in store.filter_chunks(**scope.filters())}
        k = self.cfg.top_k
        # 1) the passages behind the quiz questions being discussed (no embedding call)
        if ctx and ctx.chunk_ids:
            found = [RetrievedChunk(in_scope[i], 1.0) for i in dict.fromkeys(ctx.chunk_ids) if i in in_scope]
            if found:
                return found, hint
        # 2) "explain that again": reuse exactly what the previous answer was built on
        if pure and last:
            found = [RetrievedChunk(in_scope[i], 1.0) for i in last.context_chunk_ids if i in in_scope]
            if found:
                return found, hint
            if opts.knowledge == "auto" and not last.context_chunk_ids:
                return [], hint  # the previous answer used no material; do not drag unrelated passages in
        # 3) quiz / code help does not need a search unless the student asked for material only
        if ctx and opts.knowledge != "material":
            return [], hint
        # 4) summaries of a chosen scope read evenly across it instead of searching for the word "summarise"
        scoped = bool(scope.doc_id or scope.unit or scope.topic)
        if (cc.wants_summary(message) and scoped) or cc.is_generic_summary(message):
            return scope_chunks(store, scope, k + 3), hint
        query = hint if (pure or not ctx) else " ".join(ctx.topics) or hint
        try:
            return self.rag.retrieve(sess, query or message, scope, k), hint
        except ProviderError as exc:
            if opts.knowledge == "material":
                raise AssistantError(f"Your material could not be searched: {exc.user_message}") from exc
            notices.append(f"Your material could not be searched ({exc.user_message}) This answer does not use it.")
            return [], hint

    # ---------------------------------------------------------------- prompt rules
    @staticmethod
    def _grounding_rules(knowledge: str, has_passages: bool, has_record: bool) -> str:
        if knowledge == "material" and has_passages:
            return ("Answer ONLY from the study material passages (and the quiz or coding record, if present). Cite them. If they do "
                    "not cover the question, answer GROUNDING: not_found, say what is missing, and do NOT answer from general knowledge.")
        if has_passages:
            return ("Prefer the study material passages and cite them. If they do not cover the question, first say that the uploaded "
                    "material does not cover it, then you may answer from general knowledge (GROUNDING: general, no citations). "
                    "Mark any outside additions clearly as general knowledge.")
        record = " Base statements about the student's quiz or code on the record." if has_record else ""
        return ("No study material passages are provided for this message. Answer from general knowledge, cite nothing, and do not "
                "claim anything about what the student's documents contain." + record)

    @staticmethod
    def _task_rules(ctx: cc.StudyContext | None, message: str) -> str:
        rules = ["If asked for a practice question, write ONE new question (state it is for practice), do not reveal its answer, and "
                 "invite the student to reply with theirs.",
                 "For 'explain that again', 'simpler' or 'another example', continue from the earlier conversation without repeating it word for word."]
        if ctx and ctx.kind == "quiz":
            rules.append("Explain why the recorded correct answer is right and why the student's answer is not. If you believe the "
                         "recorded key is wrong or ambiguous, say so honestly.")
        if ctx and ctx.kind == "coding":
            if cc.wants_full_solution(message) and ctx.unlocked and not cc.wants_hint(message):
                rules.append("The student has submitted an attempt and now asks for the solution: you may give complete code, with explanation.")
            else:
                rules.append("Coach, do not solve: give hints, point at the mistake, and use at most a few lines of illustrative code. "
                             "Do NOT write the complete solution." +
                             ("" if ctx.unlocked else " The full solution becomes available after the student submits an attempt."))
        return "\n".join(f"- {r}" for r in rules)

    # ---------------------------------------------------------------- main entry
    def ask(self, sess: SessionData, message: str, options: ChatOptions | None = None,
            progress: Progress = lambda f, d="": None) -> ChatMessage | None:
        """Answer one message. The exchange is stored only on success; returns None if the chat was cleared meanwhile."""
        opts = options or ChatOptions()
        message = (message or "").strip()
        if not message:
            raise AssistantError("Type a question first.")
        if len(message) > MAX_MESSAGE_CHARS:
            raise AssistantError(f"That message is too long ({len(message)} characters; the limit is {MAX_MESSAGE_CHARS}).")
        message = safety.redact_secrets(message, [self.cfg.groq_api_key, self.cfg.gemini_api_key])
        generation = sess.indexes.get("chat_generation", 0)
        history_list = sess.chat_history  # a session reset replaces this list

        def cancelled() -> bool:
            return sess.chat_history is not history_list or sess.indexes.get("chat_generation", 0) != generation

        last = self._last_answer(sess)
        refers = bool(last) and cc.leans_on_history(message)
        pure = bool(last) and cc.is_pure_followup(message)

        def finish(reply: ChatMessage) -> ChatMessage | None:
            if cancelled():
                return None
            sess.chat_history.extend([ChatMessage(role="user", content=message), reply])
            del sess.chat_history[:-MAX_STORED_MESSAGES]
            return reply

        def local(text: str) -> ChatMessage | None:
            return finish(ChatMessage(role="assistant", content=text, grounding="info"))

        if last is None and cc.is_pure_followup(message):
            return local("There is nothing earlier in this conversation to refer to yet. Ask me about a topic first.")
        progress(0.1, "Understanding your question")
        ctx, cannot = self._study_context(sess, message, opts.focus or "auto", last, refers)
        if cannot:
            return local(cannot)
        if opts.knowledge == "material" and ctx is None and len(self.rag.store(sess)) == 0:
            return local("No study material is indexed yet. Upload a PDF or add a syllabus on **My Study Material**, or switch "
                         "“Knowledge source” to **Auto**.")
        notices: list[str] = []
        progress(0.3, "Searching your material")
        results, hint = self._passages(sess, message, opts, last, pure, refers, ctx, notices)
        if opts.knowledge == "material" and ctx is None and not results:
            return local("No indexed passages match the selected document, unit and topic.")
        # document text is untrusted: neutralise it before it goes into the prompt (the originals are kept for display)
        cleaned = [RetrievedChunk(r.chunk.model_copy(update={f: safety.neutralize(getattr(r.chunk, f))
                                                             for f in ("text", "file_name", "unit", "topic")}), r.score)
                   for r in results]
        context, refs = build_context(cleaned, min(self.cfg.chat_context_chars, self.cfg.max_context_chars))
        # the context builder trims to its character budget, so the refs are a prefix of the results
        by_label = {ref.label: results[i].chunk for i, ref in enumerate(refs)}
        if by_label and all(c.source_type == "syllabus" for c in by_label.values()):
            notices.append("Your syllabus lists topics only, so explanations beyond the topic names are general knowledge.")

        history = model_history(sess.chat_history, self.cfg.chat_history_messages, self.cfg.chat_history_chars)
        system = prompt_manager.load_prompt("assistant_system")
        prompt = prompt_manager.render(
            "assistant_turn", profile=sess.profile.to_prompt_text(), style=style_instructions(sess.profile),
            grounding_rules=self._grounding_rules(opts.knowledge, bool(refs), ctx is not None),
            task_rules=self._task_rules(ctx, message), history=history, material=context or "(none)",
            study_context=safety.neutralize(ctx.text) if ctx else "(none)", message=safety.neutralize(message),
            citation_rule=CITATION_RULE if refs else "Do not use any [S] labels: no passages were supplied.")
        progress(0.55, "Writing the answer")
        try:
            provider = self._provider(opts.provider or None)
            raw = call_llm(provider, prompt, system, self.cfg.chat_max_tokens, self._sleep, temperature=0.3, json_mode=False)
        except ProviderError as exc:
            log.warning("Assistant provider call failed: %s", type(exc).__name__)
            raise AssistantError(exc.user_message) from exc
        if refs and (ctx is None or opts.knowledge == "material") and not cancelled():
            raw = self._add_missing_citations(provider, prompt, system, raw, set(by_label))
        progress(0.9, "Checking sources")
        if any(safety.strip_instructions(c.text)[1] for c in by_label.values()):
            notices.append(INJECTION_NOTICE)
        if ctx and ctx.withheld:
            notices.append("Answers to questions in the quiz you are taking right now are withheld until you submit it.")
        english = sess.profile.language.strip().lower() == "english"
        reply = self._check_answer(raw, message, opts, ctx, refs, by_label, system, notices, english)
        reply.provider, reply.model, reply.topic_hint = provider.name, provider.model, hint
        reply.context_chunk_ids = [r.chunk_id for r in refs]
        if ctx:
            reply.context_kind, reply.focus_ref = ctx.kind, ctx.focus_ref
        return finish(reply)

    # ---------------------------------------------------------------- answer checks
    def _add_missing_citations(self, provider: BaseProvider, prompt: str, system: str, raw: str, labels: set[str]) -> str:
        """Models sometimes answer from the passages but forget the labels. Ask once for them; otherwise keep the draft
        (it is then shown as not source-verified). Labels are never added by the application itself."""
        match = _GROUNDING_LINE.search(raw or "")
        declared = match.group(1).lower() if match else ""
        if declared not in ("", "material", "partial") or not (raw or "").strip() or normalize_citations(raw, labels)[1]:
            return raw
        try:
            second = call_llm(provider, prompt + REPAIR_REQUEST.format(draft=safety.neutralize(raw)[:5000]), system,
                              self.cfg.chat_max_tokens, self._sleep, temperature=0, json_mode=False)
        except ProviderError as exc:
            log.warning("Citation repair unavailable: %s", type(exc).__name__)
            return raw
        body = _GROUNDING_LINE.sub("", second or "").strip()
        return second if body and normalize_citations(second, labels)[1] else raw

    def _check_answer(self, raw: str, message: str, opts: ChatOptions, ctx: cc.StudyContext | None, refs, by_label: dict,
                      system: str, notices: list[str], english: bool = True) -> ChatMessage:
        match = _GROUNDING_LINE.search(raw or "")
        declared = re.sub(r"[ -]", "_", match.group(1).lower()).replace("notfound", "not_found") if match else ""
        text = _GROUNDING_LINE.sub("", raw or "").strip()
        if not text:
            raise AssistantError("The model returned an empty answer. Please try again.")
        text = safety.redact_secrets(text, [self.cfg.groq_api_key, self.cfg.gemini_api_key])
        if safety.leaks_prompt(text, system):
            return ChatMessage(role="assistant", content=REFUSED, grounding="info")
        text, cited = normalize_citations(text, set(by_label))
        grounding = decide_grounding(declared, cited, bool(refs), ctx is not None)
        if opts.knowledge == "material":  # strict: nothing from general knowledge, and an answer must point at a passage
            if grounding == "not_found" or declared in ("general", "not_found"):
                return ChatMessage(role="assistant", content=NOT_COVERED, grounding="not_found", notices=notices)
            if refs and not cited:
                return ChatMessage(role="assistant", content=UNSUPPORTED, grounding="not_found", notices=notices)
        if grounding == "not_found":
            cited = []
            text = re.sub(r"\[S\d+\]", "", text)
            notices.append(OUTSIDE_NOTICE)
        # syllabus entries are topic lists, so there is no wording to compare against
        checks = check_citations(text, {k: c.text for k, c in by_label.items() if k in cited and c.source_type == "pdf"}, english)
        weak = sorted((k for k, v in checks.items() if v == "weak"), key=lambda k: int(k[1:]))
        if weak:
            if grounding in ("material", "partial") and all(checks.get(k) == "weak" for k in cited):
                grounding = "unverified"
            notices.append(f"Check {', '.join(f'[{k}]' for k in weak)}: the passage's wording does not clearly contain what the "
                           "answer says there.")
        if checks and all(v == "unchecked" for v in checks.values()) and grounding in ("material", "partial") and not english:
            notices.append("The citations could not be wording-checked because the answer is not in English.")
        if grounding == "unverified" and not weak:
            notices.append("Passages from your material were supplied but the answer cites none of them, so check it against your notes.")
        if ctx and ctx.kind == "coding":
            hinting = not ctx.unlocked or not (cc.wants_full_solution(message) and not cc.wants_hint(message))
            if hinting:
                text, hidden = safety.withhold_long_code(text)
                if hidden:
                    notices.append("A long code block was hidden so the hint does not give the solution away.")
            if ctx.executed:
                notices.append(f"The test result ({ctx.passed} passed) comes from a sandbox run; this explanation is AI analysis and "
                               "any new code in it has not been run.")
            else:
                notices.append("Your code has not been executed. This is AI analysis and can be wrong.")
            if ctx.draft_differs:
                notices.append("Your editor has changes that were not submitted; they have not been evaluated.")
        elif safety.has_code_block(text) or safety.has_code_block(message):
            notices.append("AI-written analysis: no code in this conversation has been executed.")
        sources = [ChatSource(label=r.label, chunk_id=r.chunk_id, file_name=r.file_name, page=r.page,
                              page_end=by_label[r.label].page_end, unit=r.unit, topic=r.topic, excerpt=by_label[r.label].text[:600],
                              check=checks.get(r.label, ""))
                   for r in refs if r.label in cited]
        sources.sort(key=lambda s: int(s.label[1:]))
        return ChatMessage(role="assistant", content=safety.safe_markdown(text), grounding=grounding, sources=sources, notices=notices)


# ---------------------------------------------------------------- suggestions
def starter_prompts(sess: SessionData, rag: RAGPipeline) -> list[tuple[str, str]]:
    """Up to four (card label, message) pairs that are useful for what this session actually contains."""
    out: list[tuple[str, str]] = []
    topics = [t for t in rag.topics_for(sess) if t]
    if topics:
        out.append((f"📄 Summarise “{topics[0][:40]}” from my notes", f"Summarise the topic {topics[0]} from my study material."))
        if len(topics) > 1:
            out.append((f"⚖️ Compare “{topics[0][:24]}” and “{topics[1][:24]}”",
                        f"Compare {topics[0]} and {topics[1]} using my study material."))
    attempts = an.submitted_attempts(sess)
    if attempts:
        if any(i.status in an.MISSED for i in attempts[-1].result.items):
            out.insert(0, ("❌ Explain my incorrect quiz answers", "Explain the questions I got wrong in my last quiz."))
        out.insert(1, ("🎯 What should I revise next?", "What should I revise next, based on my weak topics?"))
    if current_workspace(sess) is not None:
        out.insert(0, ("💡 Hint for my coding challenge", "Give me a hint for my coding challenge without giving the solution."))
    subject = sess.profile.subject or "my subject"
    defaults = [("🧠 Explain recursion with an analogy", "Explain recursion in simple language with an analogy."),
                ("⏱️ Time complexity, step by step", "Explain time and space complexity step by step with an example."),
                (f"📝 Practice question on {subject[:30]}", f"Give me a practice question on {subject}."),
                ("🔍 Binary search vs linear search", "Compare binary search and linear search with an example.")]
    for item in defaults:
        if len(out) >= 4:
            break
        out.append(item)
    return out[:4]


def followup_prompts(last: ChatMessage | None) -> list[str]:
    if last is None or last.grounding == "info":
        return []
    if last.context_kind == "coding":
        return ["Give me another hint for this", "Explain the time and space complexity of this", "What edge cases am I missing in this?"]
    if last.context_kind == "quiz":
        return ["Explain that more simply", "Give me a similar practice question on this", "What should I revise next?"]
    return ["Make it simpler", "Give me another example of this", "Give me a practice question on this"]
