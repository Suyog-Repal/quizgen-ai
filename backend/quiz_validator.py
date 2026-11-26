"""Parse and strictly validate LLM quiz output. No LLM calls and no generation logic live here."""
from __future__ import annotations

import json
import re

from pydantic import ValidationError

from models.document_models import Chunk, SourceRef
from models.quiz_models import DEFAULT_MARKS, Question

LETTERS = "ABCD"
_STOP = set("this that with from have been were which their there about would could should these those into than then them they what when where while does such also only other more most some each both very".split())


class QuizValidationError(Exception):
    """`errors` is a list of human-readable problems, suitable for feeding back to the model."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors[:5]))
        self.errors = errors


def parse_json(raw: str, key: str = "questions") -> dict:
    """Extract a JSON object from model output (tolerates code fences and surrounding prose)."""
    text = (raw or "").strip()
    if not text:
        raise QuizValidationError(["The response was empty."])
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    try:
        data = json.loads(text, strict=False)  # models sometimes emit raw newlines inside strings
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise QuizValidationError(["The response was not valid JSON."]) from None
        try:
            data = json.loads(text[start:end + 1], strict=False)
        except json.JSONDecodeError as exc:
            raise QuizValidationError([f"The response was not valid JSON ({exc.msg} at position {exc.pos})."]) from None
    if isinstance(data, list):
        data = {key: data}
    if not isinstance(data, dict) or not isinstance(data.get(key), list):
        raise QuizValidationError([f'The JSON must be an object with a "{key}" list.'])
    return data


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def option_key(s: str) -> str:
    """Identity of an answer option. Case, spacing, quoting and closing punctuation are ignored; operators and brackets are
    NOT, so "(r + 1) % n" and "(r - 1) % n", or "O(n)" and "O(n!)", stay different options."""
    s = re.sub(r"\s+", " ", str(s).strip().lower()).strip("`\"'“”‘’ ")
    s = re.sub(r"([a-z]{2}|\))\s*[.;,!?]+$", r"\1", s)  # sentence punctuation after a word, but "n!" keeps its "!"
    return re.sub(r" ?([^\w ]) ?", r"\1", s)


def _words(s: str) -> set[str]:
    return {w for w in _norm_text(s).split() if len(w) >= 4 and w not in _STOP}


_LABEL_REF = re.compile(
    r"\s*[(\[,;]?\s*(?:(?:as\s+)?(?:described|stated|noted|mentioned|shown|given|defined)\s+in|per|according\s+to|in)?"
    r"\s*\[?\bS\d{1,2}\b\]?\s*\)?(?=[\s.,;:)]|$)", re.I)


def strip_source_labels(text: str) -> str:
    """Remove internal citation labels (S1, 'per S2', '(S4)') that the model sometimes leaks into student-facing text."""
    cleaned = _LABEL_REF.sub("", text)
    return re.sub(r"\s+([.,;:])", r"\1", re.sub(r"\s{2,}", " ", cleaned)).strip()


_AMBIGUOUS_OPTION = re.compile(
    r"^\s*(?:(?:all|none)\s+of\s+(?:the\s+)?(?:above|these|them)|(?:both\s+)?[a-d]\s*(?:and|&|,)\s*[a-d]|(?:a|b|c|d)\s+and\s+(?:a|b|c|d))\s*\.?\s*$",
    re.I)


def _stem_set(text: str) -> set[str]:
    from backend.quiz_evaluator import _stems
    return {w for w in _stems(text) if len(w) >= 3 and w not in _STOP}


_NEGATED = re.compile(r"\b(not|except|never|incorrect|false|least|cannot|isn't|doesn't|don't)\b", re.I)
SHORT_TERM_WORDS = 3  # a keyed option this short is a name or term, which must literally come from the source


def _support(text: str, source: str) -> float:
    """Share of the text's content word stems found in the source (1.0 when there is nothing to check)."""
    words = _stem_set(text)
    return len(words & _stem_set(source)) / len(words) if words else 1.0


def quality_problems(qtype: str, text: str, options: list[str], answer: str, explanation: str,
                     chunk: Chunk | None, tag: str, soft: list[str] | None = None) -> list[str]:
    """Deterministic checks for ambiguity, source support and explanation/key agreement.

    Word matching cannot judge a paraphrased answer or a "which is NOT" question. When `soft` is given, those particular
    findings are put there instead: the caller must then have an independent review confirm the question, or reject it.
    Without `soft` they are ordinary errors.
    """
    errs: list[str] = []
    if qtype == "mcq" and len(options) == 4 and answer in "ABCD":
        for o in options:
            if _AMBIGUOUS_OPTION.match(o):
                errs.append(f"{tag}: option '{o}' is ambiguous (avoid 'all/none of the above' or 'A and B' options).")
        key_idx = "ABCD".index(answer)
        # Explanation should talk about the keyed option. Compare only each option's distinguishing words
        # (words shared by several options, like "search", say nothing about which option is meant).
        stems = [_stem_set(o) for o in options]
        shared = {w for w in set().union(*stems) if sum(w in st for st in stems) >= 2}
        unique = [st - shared for st in stems]
        expl = _stem_set(explanation)
        cover = [len(u & expl) / len(u) if u else None for u in unique]
        others = [(c, i) for i, c in enumerate(cover) if i != key_idx and c is not None]
        if cover[key_idx] is not None and cover[key_idx] < 0.34 and others and max(others)[0] >= 0.99:
            errs.append(f"{tag}: the explanation appears to describe option {'ABCD'[max(others)[1]]}, not the keyed answer {answer}; "
                        "make the key and explanation agree.")
    if chunk is not None and chunk.source_type == "pdf":
        if qtype == "mcq" and len(options) == 4 and answer in "ABCD":
            ans_text = options[ord(answer) - 65]
        elif qtype in ("fill_blank", "short_answer"):
            ans_text = answer
        else:
            ans_text = ""
        negated = qtype == "mcq" and bool(_NEGATED.search(text))
        deferred = errs if soft is None else soft
        if len(_stem_set(ans_text)) >= 3 and _support(ans_text, chunk.text) < 0.25:
            (deferred if negated else errs).append(
                f"{tag}: the keyed answer is not supported by the cited source; base the answer on the source text.")
        elif qtype == "mcq" and len(options) == 4 and answer in "ABCD":
            # The keyed option's *distinguishing* words (those not shared with the other options) must appear in the source.
            # Otherwise an answer like "Heap Sort" would pass on the shared word "sort" although the source never mentions heaps.
            stems = [_stem_set(o) for o in options]
            key = stems["ABCD".index(answer)]
            distinct = {w for w in key if sum(w in st for st in stems) == 1 and len(w) >= 4}
            if distinct and not (distinct & _stem_set(chunk.text)):
                sentence = len(ans_text.split()) > SHORT_TERM_WORDS
                (deferred if negated or sentence else errs).append(f"{tag}: the keyed answer ({', '.join(sorted(distinct))}) does not appear in the cited source; "
                            "base the answer on the source text.")
    return errs


def _normalize_type(t) -> str:
    t = str(t or "").strip().lower().replace("-", "_").replace(" ", "_").replace("/", "_")
    aliases = {"multiple_choice": "mcq", "multiple_choice_question": "mcq", "truefalse": "true_false", "true_false": "true_false",
               "tf": "true_false", "fill_in_the_blank": "fill_blank", "fill_in_the_blanks": "fill_blank", "fill_blanks": "fill_blank",
               "fill_in_blank": "fill_blank", "short": "short_answer", "shortanswer": "short_answer"}
    return aliases.get(t, t)


def _strip_label(opt: str) -> str:
    return re.sub(r"^\s*(?:\(?[A-Da-d][\).:]|\(?[A-Da-d]\)|option\s+[A-Da-d][\).:]?)\s+", "", str(opt)).strip()


def _normalize_mcq_answer(ans, options: list[str]) -> str | None:
    a = str(ans).strip()
    m = re.fullmatch(r"(?:option\s+)?\(?([A-Da-d])\)?[\).:]?", a, flags=re.I)
    if m:
        return m.group(1).upper()
    m = re.match(r"^\(?([A-Da-d])[\).:]\s", a)
    if m:
        return m.group(1).upper()
    for i, o in enumerate(options):  # full option text given instead of a letter
        if option_key(o) == option_key(a):
            return LETTERS[i]
    return None


def _normalize_tf(ans) -> str | None:
    a = str(ans).strip().lower().rstrip(".")
    return {"true": "True", "t": "True", "false": "False", "f": "False"}.get(a)


def _clean_list(v) -> list[str]:
    if v in (None, ""):
        return []
    if isinstance(v, str):
        v = [v]
    return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []


def validate_question(raw: dict, idx: int, *, sources: dict[str, SourceRef], chunks: dict[str, Chunk],
                      grounded: bool, want_type: str, want_difficulty: str, soft: list[str] | None = None) -> Question:
    """Validate one raw question dict -> Question. Raises QuizValidationError listing every problem.

    See quality_problems for `soft`: findings placed there must be cleared by an independent review before the question is used.
    """
    tag = f"Question {idx}"
    errs: list[str] = []
    if not isinstance(raw, dict):
        raise QuizValidationError([f"{tag}: must be an object."])

    qtype = _normalize_type(raw.get("type"))
    if qtype not in ("mcq", "true_false", "fill_blank", "short_answer"):
        raise QuizValidationError([f"{tag}: invalid type {raw.get('type')!r}; use mcq, true_false, fill_blank or short_answer."])
    if want_type != "mixed" and qtype != want_type:
        errs.append(f"{tag}: type must be '{want_type}' but was '{qtype}'.")

    text = strip_source_labels(str(raw.get("question") or "").strip())
    if len(text) < 10:
        errs.append(f"{tag}: question text is missing or too short.")

    options: list[str] = []
    answer = str(raw.get("correct_answer") if raw.get("correct_answer") is not None else "").strip()
    accepted: list[str] = []
    key_points: list[str] = []

    if qtype == "mcq":
        options = [strip_source_labels(_strip_label(o)) for o in (raw.get("options") or []) if str(o).strip()]
        if len(options) != 4:
            errs.append(f"{tag}: an MCQ needs exactly 4 options, got {len(options)}.")
        elif len({option_key(o) for o in options}) != 4:
            errs.append(f"{tag}: MCQ options must all be different.")
        letter = _normalize_mcq_answer(answer, options)
        if letter is None:
            errs.append(f"{tag}: correct_answer must be a single letter A-D, got {answer!r}.")
        else:
            answer = letter
    elif qtype == "true_false":
        tf = _normalize_tf(answer)
        if tf is None:
            errs.append(f"{tag}: correct_answer must be True or False.")
        else:
            answer = tf
    elif qtype == "fill_blank":
        if not re.search(r"_{3,}", text):
            errs.append(f"{tag}: a fill_blank question must contain ____ marking the blank.")
        if not answer or len(answer) > 80:
            errs.append(f"{tag}: correct_answer must be the missing word or phrase (max 80 characters).")
        accepted = _clean_list(raw.get("accepted_answers"))
    else:
        if len(answer) < 5:
            errs.append(f"{tag}: a short_answer question needs a model answer.")
        key_points = _clean_list(raw.get("key_points"))
        key_points = key_points[:6]  # extra points are trimmed; fewer than two cannot be scored
        if len(key_points) < 2:
            errs.append(f"{tag}: a short_answer question needs 2-6 key_points.")

    explanation = strip_source_labels(str(raw.get("explanation") or "").strip())
    if len(explanation) < 10:
        errs.append(f"{tag}: explanation is missing or too short.")

    diff = str(raw.get("difficulty") or "").strip().title()
    if diff not in ("Easy", "Medium", "Hard"):
        errs.append(f"{tag}: difficulty must be Easy, Medium or Hard.")
    elif want_difficulty != "Mixed" and diff != want_difficulty:
        errs.append(f"{tag}: difficulty must be {want_difficulty} but was {diff}.")

    try:
        marks = int(raw.get("marks", DEFAULT_MARKS.get(qtype, 1)))
    except (TypeError, ValueError):
        marks = -1
    if not 1 <= marks <= 5:
        errs.append(f"{tag}: marks must be a whole number from 1 to 5.")

    src: SourceRef | None = None
    topic, unit = str(raw.get("topic") or "").strip(), str(raw.get("unit") or "").strip()
    if grounded:
        label = str(raw.get("source") or "").strip().strip("[]").upper()
        if label not in sources:
            errs.append(f"{tag}: source must be one of {', '.join(sources)} (got {raw.get('source')!r}).")
        else:
            src = sources[label]
            chunk = chunks[label]
            topic, unit = chunk.topic or topic, chunk.unit or unit  # trust the retrieved metadata over the model
            if chunk.source_type == "pdf":
                shared = _stem_set(text + " " + answer + " " + " ".join(options)) & _stem_set(chunk.text)
                if len(shared) < 2:
                    errs.append(f"{tag}: the question does not match the content of its cited source {label}.")
                if qtype == "fill_blank" and answer and _norm_text(answer) not in _norm_text(chunk.text):
                    errs.append(f"{tag}: the blank's answer '{answer}' does not appear in cited source {label}.")
    chunk_for_check = chunks.get(str(raw.get("source") or "").strip().strip("[]").upper()) if grounded else None
    if not errs:
        errs.extend(quality_problems(qtype, text, options, answer, explanation, chunk_for_check, tag, soft))
        if errs and chunk_for_check is not None and any("source" in e for e in errs):
            keyed = options[ord(answer) - 65] if qtype == "mcq" else answer
            better = [label for label, c in chunks.items() if c is not chunk_for_check and _support(keyed, c.text) >= 0.75]
            if better:  # help the repair: never re-point the citation automatically
                errs.append(f"{tag}: passage {better[0]} appears to contain that answer; cite it only if the question is about it.")
    if errs:
        raise QuizValidationError(errs)

    try:
        return Question(id=f"q{idx}", type=qtype, question=text, options=options, correct_answer=answer,
                        accepted_answers=accepted, key_points=key_points, explanation=explanation, difficulty=diff,
                        topic=topic[:120], unit=unit[:120], marks=marks, source=src)
    except ValidationError as exc:  # defensive: schema-level failure
        raise QuizValidationError([f"{tag}: {e['loc'][0]}: {e['msg']}" for e in exc.errors()]) from exc


def _too_similar(a: str, b: str) -> bool:
    wa, wb = set(_norm_text(a).split()), set(_norm_text(b).split())
    return bool(wa and wb) and len(wa & wb) / len(wa | wb) >= 0.8


def validate_quiz_payload(raw: str, *, n: int, sources: dict[str, SourceRef], chunks: dict[str, Chunk], grounded: bool,
                          want_type: str, want_difficulty: str) -> list[Question]:
    """Parse + validate the whole response. Returns exactly `n` valid, distinct questions or raises."""
    data = parse_json(raw)
    items = data["questions"]
    errs: list[str] = []
    if len(items) < n:
        errs.append(f"Expected {n} questions but got {len(items)}.")
    questions: list[Question] = []
    for i, item in enumerate(items[:n], start=1):
        try:
            questions.append(validate_question(item, i, sources=sources, chunks=chunks, grounded=grounded,
                                               want_type=want_type, want_difficulty=want_difficulty))
        except QuizValidationError as exc:
            errs.extend(exc.errors)
    for i, qa in enumerate(questions):
        for j in range(i):
            if _too_similar(qa.question, questions[j].question):
                errs.append(f"Question {i + 1} duplicates question {j + 1}; write a different question.")
                break
    if errs:
        raise QuizValidationError(errs)
    return questions
