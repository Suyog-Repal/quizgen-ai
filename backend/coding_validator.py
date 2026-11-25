"""Strict validation of generated coding questions and problems. Mirrors quiz_validator: exact errors are fed back for repair."""
from __future__ import annotations

import json
import re

from backend.quiz_validator import QuizValidationError, _norm_text, _too_similar, parse_json
from models.coding_models import BLANK, EDITOR_LANG, LANG_KEY, CodingProblem, IOCase
from models.quiz_models import DEFAULT_MARKS, Question

MAX_CODE = 3000
MAX_OUTPUT = 300
LETTERS = "ABCD"


def strip_fences(code: str) -> str:
    code = str(code or "").replace("\r\n", "\n").strip("\n")
    m = re.match(r"^```[\w+#-]*\n(.*?)\n?```\s*$", code, flags=re.S)
    return (m.group(1) if m else code).rstrip()


def _letter(ans: str, options: list[str]) -> str | None:
    a = str(ans).strip()
    m = re.fullmatch(r"(?:option\s+)?\(?([A-Da-d])\)?[\).:]?", a)
    if m:
        return m.group(1).upper()
    for i, o in enumerate(options):
        if _norm_text(o) == _norm_text(a):
            return LETTERS[i]
    return None


def _strip_option_label(o: str) -> str:
    return re.sub(r"^\s*\(?[A-Da-d][\).:]\s+", "", str(o)).strip()


def validate_coding_question(raw: dict, idx: int, *, language: str, topic: str, difficulty: str, kind: str) -> Question:
    tag, errs = f"Question {idx}", []
    if not isinstance(raw, dict):
        raise QuizValidationError([f"{tag}: must be an object."])
    sub = str(raw.get("subtype") or "").strip().lower().replace(" ", "_").replace("-", "_")
    sub = {"mcq": "programming_mcq", "output": "output_prediction", "predict_output": "output_prediction"}.get(sub, sub)
    if sub not in ("programming_mcq", "output_prediction", "debugging"):
        raise QuizValidationError([f"{tag}: subtype must be programming_mcq, output_prediction or debugging."])
    if kind not in ("mixed", "") and sub != kind:
        errs.append(f"{tag}: subtype must be '{kind}' but was '{sub}'.")

    text = str(raw.get("question") or "").strip()
    if len(text) < 10:
        errs.append(f"{tag}: question text is missing or too short.")
    code = strip_fences(raw.get("code"))
    if sub in ("output_prediction", "debugging") and not code:
        errs.append(f"{tag}: {sub} questions need a code snippet.")
    if len(code) > MAX_CODE:
        errs.append(f"{tag}: the code snippet is too long (max {MAX_CODE} characters).")
    explanation = str(raw.get("explanation") or "").strip()
    if len(explanation) < 10:
        errs.append(f"{tag}: explanation is missing or too short.")
    diff = str(raw.get("difficulty") or "").strip().title()
    if diff not in ("Easy", "Medium", "Hard"):
        errs.append(f"{tag}: difficulty must be Easy, Medium or Hard.")
    elif difficulty != "Mixed" and diff != difficulty:
        errs.append(f"{tag}: difficulty must be {difficulty} but was {diff}.")
    try:
        marks = int(raw.get("marks", 1))
    except (TypeError, ValueError):
        marks = -1
    if not 1 <= marks <= 5:
        errs.append(f"{tag}: marks must be a whole number from 1 to 5.")

    qtype, options, answer = "mcq", [], str(raw.get("correct_answer") if raw.get("correct_answer") is not None else "").strip()
    if sub == "output_prediction":
        qtype = "output"
        answer = strip_fences(answer)
        if not answer or len(answer) > MAX_OUTPUT:
            errs.append(f"{tag}: correct_answer must be the exact program output (1-{MAX_OUTPUT} characters).")
    else:
        options = [_strip_option_label(o) for o in (raw.get("options") or []) if str(o).strip()]
        if len(options) != 4:
            errs.append(f"{tag}: needs exactly 4 options, got {len(options)}.")
        elif len({_norm_text(o) for o in options}) != 4:
            errs.append(f"{tag}: options must all be different.")
        letter = _letter(answer, options)
        if letter is None:
            errs.append(f"{tag}: correct_answer must be a single letter A-D.")
        else:
            answer = letter
    if errs:
        raise QuizValidationError(errs)
    return Question(id=f"q{idx}", type=qtype, question=text, options=options, correct_answer=answer, explanation=explanation,
                    difficulty=diff, topic=topic, marks=marks or DEFAULT_MARKS[qtype], code=code, language=language, subtype=sub)


def validate_coding_quiz_payload(raw: str, *, n: int, language: str, topic: str, difficulty: str, kind: str) -> list[Question]:
    items = parse_json(raw)["questions"]
    errs: list[str] = []
    if len(items) < n:
        errs.append(f"Expected {n} questions but got {len(items)}.")
    qs: list[Question] = []
    for i, item in enumerate(items[:n], 1):
        try:
            qs.append(validate_coding_question(item, i, language=language, topic=topic, difficulty=difficulty, kind=kind))
        except QuizValidationError as exc:
            errs.extend(exc.errors)
    for i, a in enumerate(qs):
        for j in range(i):
            if _too_similar(a.question + " " + a.code, qs[j].question + " " + qs[j].code):
                errs.append(f"Question {i + 1} duplicates question {j + 1}; write a different question.")
                break
    if errs:
        raise QuizValidationError(errs)
    return qs


def validate_problem_payload(raw: str, *, kind: str, language: str, topic: str, difficulty: str) -> CodingProblem:
    text = (raw or "").strip()
    if not text:
        raise QuizValidationError(["The response was empty."])
    try:  # a single object, not {"questions": [...]}
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start:end + 1], strict=False)
    except ValueError as exc:  # JSONDecodeError is a ValueError
        raise QuizValidationError([f"The response was not valid JSON ({exc})."]) from None
    if not isinstance(data, dict):
        raise QuizValidationError(["The JSON must be a single object."])

    errs: list[str] = []

    def s(key: str, minlen: int = 1, maxlen: int = 4000) -> str:
        v = str(data.get(key) or "").strip()
        if len(v) < minlen:
            errs.append(f"{key} is missing or too short.")
        if len(v) > maxlen:
            errs.append(f"{key} is too long.")
        return v

    title, statement = s("title", 3, 120), s("statement", 40)
    input_format, output_format, constraints = s("input_format", 1), s("output_format", 1), s("constraints", 1)
    sample_in = str(data.get("sample_input") if data.get("sample_input") is not None else "")
    sample_out = s("sample_output", 1, 2000)
    explanation = s("explanation", 10)
    solution = strip_fences(data.get("solution"))
    if kind == "problem" and len(solution) < 20:  # completion challenges: we build the reference ourselves below
        errs.append("solution is missing.")
    diff = str(data.get("difficulty") or "").strip().title()
    if diff not in ("Easy", "Medium", "Hard"):
        errs.append("difficulty must be Easy, Medium or Hard.")
    elif difficulty != "Mixed" and diff != difficulty:
        errs.append(f"difficulty must be {difficulty} but was {diff}.")

    tests: list[IOCase] = [IOCase(input=sample_in, expected_output=sample_out, hidden=False)]
    seen = {sample_in.strip()}
    for i, t in enumerate(data.get("tests") or [], 1):
        if not isinstance(t, dict) or not str(t.get("expected_output", "")).strip():
            errs.append(f"test {i} needs an input and a non-empty expected_output.")
            continue
        inp = str(t.get("input") if t.get("input") is not None else "")
        if inp.strip() in seen:
            continue
        seen.add(inp.strip())
        tests.append(IOCase(input=inp, expected_output=str(t["expected_output"]).strip(), hidden=True))
    if len(tests) < 4:
        errs.append("Provide at least 3 distinct tests besides the sample.")

    starters: dict[str, str] = {}
    accepted: list[str] = []
    if kind == "problem":
        raw_starters = data.get("starter_code") if isinstance(data.get("starter_code"), dict) else {}
        for name, key in LANG_KEY.items():
            code = strip_fences(raw_starters.get(key) or raw_starters.get(name) or "")
            if len(code) < 10:
                errs.append(f"starter_code.{key} is missing.")
            elif key == "java" and "class Main" not in code:
                errs.append("starter_code.java must define `public class Main` (the program is run as Main).")
            starters[name] = code
        if language == "Java" and "class Main" not in solution:
            errs.append("The Java solution must define `public class Main`.")
    else:  # completion
        code = strip_fences(data.get("code"))
        if code.count(BLANK) != 1:
            errs.append(f"code must contain the marker {BLANK} exactly once where the student fills in code.")
        accepted = [strip_fences(a) for a in (data.get("accepted_completions") or []) if str(a).strip()]
        if not accepted:
            errs.append("accepted_completions needs at least one correct completion.")
        if any(BLANK in a or len(a) > 600 for a in accepted):
            errs.append("accepted_completions must be short code fragments that do not contain the marker.")
        if not errs:
            solution = code.replace(BLANK, accepted[0])  # we build the reference ourselves; never trust a separate model-written copy
            starters = {language: code}
        if language == "Java" and "class Main" not in code:
            errs.append("The Java code must define `public class Main`.")
    if errs:
        raise QuizValidationError(errs)
    return CodingProblem(kind=kind, language=language, title=title, statement=statement, input_format=input_format,
                         output_format=output_format, constraints=constraints, sample_input=sample_in, sample_output=sample_out,
                         explanation=explanation, difficulty=diff, topic=topic, tests=tests, solution=solution,
                         starter_code=starters, accepted_completions=accepted)
