"""What a chat message is about: follow-up detection, and quiz / coding / revision records drawn from the session.

Only SUBMITTED quiz attempts are ever read, so the assistant cannot leak the key of a quiz in progress. The coding record never
contains hidden tests, and contains the reference solution only after the student has chosen to reveal it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from backend import analytics as an
from backend import quiz_session as qs
from backend.coding_session import current_workspace
from backend.session_manager import SessionData
from models.quiz_models import Question, QuizAttempt, fmt_marks

MAX_QUESTIONS_IN_RECORD = 5
MAX_CODE_IN_RECORD = 5000
SHORT_FOLLOWUP_WORDS = 9

# ---------------------------------------------------------------- follow-ups
# Word lists, not language understanding: English plus common Hindi, Marathi, Hinglish, Spanish, French and German phrasings.
_REFERENTIAL = set("""
that this it its those these them previous above again another same simpler easier more earlier last
यह इसे इसको इसका इसकी इसके इस उसे उसको उसका उसकी वह वही फिर दोबारा दुबारा पुनः दूसरा पिछला पिछले पिछली ऊपर सरल आसान
हे हा याचे याची याचा यावर याला ते त्याचे त्याची पुन्हा परत आणखी अजून मागील वरील सोपे सोप्या सोपी दुसरे
ise isko iska iski iske yeh ye woh usko phir fir dobara dubara pichla upar aasan saral
esto eso este esta anterior otra otro más nuevo mismo explícalo
ça cela ceci encore autre précédent
das dies nochmal einfacher anderes vorherige gleiche
""".split())
_REFERENTIAL_PHRASES = re.compile(r"एक और|और एक|आणखी एक|aur ek|ek aur|otra vez|de nuevo|un autre|une autre|noch ein|noch mal", re.I)
_META = _REFERENTIAL | set("""
a an the of to in on for with about and or but so is are was were be do does did can could would will should may i me my you your we
please explain explanation explaining simple simply easy make give show tell say repeat rephrase elaborate clarify expand
shorten shorter longer briefly brief short detail details detailed step steps by example examples analogy practice practise
question questions quiz test ask answer answers response reply hint hints similar new different one ones bit little further still
confused lost understand understood didnt dont not got what why how when mean means meaning word words language plain terms way
other now then also too else harder tougher topic concept point part first second ok okay thanks thank yes no sure just let lets
समझाओ समझाइए समझाएं समझाइये समझा बताओ बताइए बताएं बताइये उदाहरण अभ्यास प्रश्न सवाल मुझे में से के की का को पर करो करें कीजिए बनाओ बनाइए
दीजिए दो दें और ज़्यादा ज्यादा विस्तार संक्षेप भाषा थोड़ा कृपया क्या है हैं मतलब जवाब उत्तर पूछो रूप तरीके तरीका बारे एक भी तो
सांग सांगा समजावा समजावून समजाव द्या दे मला मध्ये चे ची चा ला वर करा आहे म्हणजे सराव थोडे सविस्तर थोडक्यात भाषेत पद्धतीने बद्दल करून
samjhao samjha samjhaiye batao bataiye udaharan mujhe mein se ke ki ka ko par karo kijiye dijiye zyada thoda kya hai matlab sawal
prashna aur ek banao
explica explicame explícame dame ejemplo pregunta práctica de vez por favor sobre puedes en un una el la lo simple
explique expliquez donne moi une exemple question pratique plus simple plaît sur peux le de s il te
erkläre erklär mir gib ein anderes beispiel frage übung noch einmal bitte darüber kannst du es
""".split())
_WORD = re.compile(r"[\u0900-\u0963\u0966-\u097F]+|[a-z0-9\u00df-\u024f]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower().replace("'", "").replace("’", ""))


def refers_back(message: str) -> bool:
    return bool(set(_tokens(message)) & _REFERENTIAL) or bool(_REFERENTIAL_PHRASES.search(message or ""))


def is_pure_followup(message: str) -> bool:
    """Nothing new to search for: 'explain that again', 'make it simpler', 'इसे फिर से समझाओ'."""
    toks = _tokens(message)
    return bool(toks) and len(toks) <= 16 and refers_back(message) and all(t in _META for t in toks)


def leans_on_history(message: str) -> bool:
    """The message only makes sense with the previous turn: a pure follow-up, or a short one such as "compare it with merge sort".
    A longer new question that merely contains "it" stands on its own."""
    return is_pure_followup(message) or (refers_back(message) and len(_tokens(message)) <= SHORT_FOLLOWUP_WORDS)


_SUMMARY = re.compile(r"\b(summari[sz]e|summary|overview|recap|key points|main (ideas|points)|saaransh|resumen|resume|zusammenfassung)\b|"
                      r"सारांश|résumé", re.I)
_GENERIC_DOC = _META | set("summarise summarize summary overview recap key main ideas points notes note document documents pdf file "
                           "material lecture lectures chapter unit module uploaded study whole entire all सारांश नोट्स यूनिट इकाई घटक "
                           "saaransh resumen résumé zusammenfassung".split())


def wants_summary(message: str) -> bool:
    return bool(_SUMMARY.search(message or ""))


def is_generic_summary(message: str) -> bool:
    return wants_summary(message) and all(t in _GENERIC_DOC or t.isdigit() for t in _tokens(message))


def mentioned_unit(message: str) -> str:
    m = re.search(r"(?:\b(?:unit|module|chapter)|यूनिट|इकाई|घटक)\s*[-:#]?\s*(\d{1,2}|[ivx]{1,5}\b)", message or "", re.I)
    if not m:
        return ""
    return str(int(m.group(1))) if m.group(1).isdigit() else m.group(1)  # int() also reads Devanagari digits


# ---------------------------------------------------------------- intent
_QUESTION_NO = re.compile(r"(?:\b(?:question|ques|q)|प्रश्न|सवाल)\s*(?:no\.?|number|#|क्रमांक|नंबर|संख्या)?\s*(\d{1,2})(?!\d)", re.I)
_REVISION = re.compile(r"what (should|do) i (need to )?(revise|study|practi[sc]e)|(recommend|suggest)\w*.{0,30}(revis|topics?)|"
                       r"revision (topics?|plan|list)|\b(my )?weak (topics?|areas?|points?)\b|topics? (to|should i) revise|"
                       r"क्या (दोहराऊं|दोहराना|रिवाइज|रिवीजन)|कमज़?ोर (विषय|टॉपिक)|काय (उजळणी|रिव्हिजन)|कमकुवत (विषय|घटक)|kya revise", re.I)
_MY_QUIZ = re.compile(r"\bmy (last |latest |previous )?(quiz|test|answers?|results?|score|mistakes)\b|"
                      r"\b(incorrect|wrong) (answers?|questions?|ones)\b|\bgot\b.{0,25}\bwrong\b|\banswered wrong\b|"
                      r"\bpreviously attempted\b|\bquestions? i (missed|attempted)\b|\blast quiz\b|"
                      r"गलत (उत्तर|जवाब|प्रश्न|सवाल)|मेर[ाेी] (क्विज़?|क्विज|जवाब|उत्तर)|चुकी?च[ीे] उत्तर|चुकलेल[ेी] (प्रश्न|उत्तर)|माझ[ीेा] (क्विझ|चाचणी|उत्तर)|"
                      r"\bgalat (jawab|answers?|uttar|sawal)\b|respuestas incorrectas|mauvaises réponses|falschen antworten", re.I)
_QUIZ_OTHER = re.compile(r"\bquiz (result|score|answer|question)s?\b|\boption [a-d]\b|\bwhy (is|was|isnt|isn't) [a-d] ", re.I)
_CODING = re.compile(r"\bmy (code|solution|submission|program)\b|\bhints?\b|\b(coding )?challenge\b|\b(this|the) (coding )?problem\b|"
                     r"\btest cases?\b|\bsubmitted code\b|\bcoding problem\b|संकेत|हिंट|मेर[ाेी] (कोड|प्रोग्राम)|माझ[ाेी] (कोड|प्रोग्राम)|"
                     r"\bmera code\b|\bpista\b|\bindice\b|\bhinweis\b", re.I)
_FULL_SOLUTION = re.compile(r"\b(full|complete|entire|whole|final|working|reference) (solution|code|program|answer)\b|"
                            r"\b(show|give|write) (me )?the (solution|code)\b|पूर[ाी] (कोड|समाधान|हल)|संपूर्ण (कोड|उत्तर)|\bpura (code|solution)\b", re.I)


def wants_full_solution(message: str) -> bool:
    return bool(_FULL_SOLUTION.search(message or ""))


def wants_hint(message: str) -> bool:
    return bool(re.search(r"\bhints?\b|\bnudge\b|\bwithout (the |giving )?(the )?(solution|answer|code)\b|संकेत|हिंट", message or "", re.I))


def wants_my_quiz(message: str) -> bool:
    return bool(_MY_QUIZ.search(message or ""))


def detect_intent(sess: SessionData, message: str) -> str:
    """'quiz', 'coding' or '' judged from the words alone (follow-ups are handled by the caller)."""
    has_quiz = bool(an.submitted_attempts(sess))
    if _QUESTION_NO.search(message) and has_quiz:
        return "quiz"
    if _CODING.search(message) and current_workspace(sess) is not None:
        return "coding"
    if _MY_QUIZ.search(message):
        return "quiz"
    if _REVISION.search(message) and an.overview(sess).has_data:
        return "quiz"
    if _QUIZ_OTHER.search(message) and has_quiz:
        return "quiz"
    return ""


@dataclass
class StudyContext:
    kind: str  # "quiz" | "coding"
    text: str
    focus_ref: str = ""
    chunk_ids: list[str] = field(default_factory=list)  # source passages of the questions discussed
    topics: list[str] = field(default_factory=list)
    unlocked: bool = False  # coding: reference solution may be discussed
    executed: bool | None = None  # coding: was the last submission really executed (None = nothing submitted)
    passed: str = ""
    draft_differs: bool = False
    withheld: int = 0  # quiz questions whose answers are hidden because they are being answered right now


# ---------------------------------------------------------------- quiz record
def _answer_text(q: Question, answer: str) -> str:
    if q.type == "mcq" and len(answer) == 1 and answer in "ABCD" and len(q.options) == 4:
        return f"{answer}. {q.options[ord(answer) - 65]}"
    return answer or "(not answered)"


def _in_progress(sess: SessionData) -> set[tuple[str, str]]:
    """(original quiz id, question id) of every question in a quiz that is being taken right now (e.g. a retry)."""
    active = qs.current(sess)
    if active is None or active.submitted:
        return set()
    return {(active.quiz.root_quiz_id, q.id) for q in active.quiz.questions}


def _question_block(a: QuizAttempt, index: int, hidden: set[tuple[str, str]] = frozenset()) -> str:
    q = a.quiz.questions[index]
    it = next(i for i in a.result.items if i.question_id == q.id)
    lines = [f"Question {index + 1} — {it.status.upper()} ({fmt_marks(it.marks_awarded)}/{it.marks_total} marks, {q.difficulty}, topic: {q.topic or 'General'})",
             f"Text: {q.question}"]
    if q.code:
        lines.append(f"Code shown:\n{q.code}")
    if q.options:
        lines.append("Options: " + " | ".join(f"{'ABCD'[i]}. {o}" for i, o in enumerate(q.options)))
    if (a.quiz.root_quiz_id, q.id) in hidden:
        lines = [lines[0].split(" — ")[0] + f" (topic: {q.topic or 'General'})", f"Text: {q.question}",
                 "The student is answering this question again right now. Its answer is deliberately withheld: do not solve it or "
                 "say which option is right. You may explain the underlying concept."]
        return "\n".join(lines)
    lines += [f"Student's answer: {_answer_text(q, it.user_answer)}", f"Recorded correct answer: {_answer_text(q, q.correct_answer)}",
              f"Recorded explanation: {q.explanation}"]
    if it.method == "ai":
        lines.append(f"Marking was AI-assisted and approximate. Marker's comment: {it.feedback}")
    return "\n".join(lines)


def _attempt_header(a: QuizAttempt) -> str:
    r = a.result
    kind = "original attempt" if a.quiz.round == 0 else f"retry round {a.quiz.round}"
    return (f"Submitted quiz “{a.quiz.title}” ({kind}): {r.correct} of {r.total_questions} correct, {r.partial} partial, "
            f"{r.incorrect} incorrect, {r.unanswered} skipped; {fmt_marks(r.marks_obtained)}/{r.total_marks} marks.")


def _record(sess: SessionData, a: QuizAttempt, indexes: list[int], ref: str, extra: str = "") -> StudyContext:
    picked = indexes[:MAX_QUESTIONS_IN_RECORD]
    hidden = _in_progress(sess)
    parts = [_attempt_header(a)] + [_question_block(a, i, hidden) for i in picked]
    if len(indexes) > len(picked):
        parts.append(f"({len(indexes) - len(picked)} further question(s) not listed.)")
    if extra:
        parts.append(extra)
    chosen = [a.quiz.questions[i] for i in picked]
    return StudyContext("quiz", "\n\n".join(parts), ref,
                        [q.source.chunk_id for q in chosen if q.source and (a.quiz.root_quiz_id, q.id) not in hidden],
                        list(dict.fromkeys(q.topic for q in chosen if q.topic)),
                        withheld=sum((a.quiz.root_quiz_id, q.id) in hidden for q in chosen))


def _missed(a: QuizAttempt) -> list[int]:
    wrong = {i.question_id for i in a.result.items if i.status in an.MISSED}
    return [k for k, q in enumerate(a.quiz.questions) if q.id in wrong]


def revision_text(sess: SessionData) -> str:
    reports = an.topic_analysis(sess)
    lines = ["Revision data computed by the application from the student's real results:"]
    for status in ("weak", "revise", "strong"):
        names = [f"{r.topic} ({r.success_pct:.0f}% of {r.evidence})" if r.success_pct is not None else r.topic
                 for r in reports if r.status == status]
        lines.append(f"{an.STATUS_LABELS[status]} topics: {', '.join(names[:8]) or 'none identified'}")
    recs = an.next_topics(sess)
    lines.append("Recommended next topics: " + ("; ".join(f"{r.topic} [{r.reason}]" for r in recs) or "none yet"))
    lines.append("Suggested quiz difficulty: " + an.quiz_progression(sess).reason)
    return "\n".join(lines)


def quiz_context(sess: SessionData, message: str, focus_ref: str = "") -> StudyContext | None:
    """Record of a submitted quiz. focus_ref pins an attempt ('quiz:<id>') or one question ('q:<id>:<qid>')."""
    attempts = an.submitted_attempts(sess)[::-1]  # newest first
    parts = focus_ref.split(":")
    pinned = next((a for a in attempts if len(parts) > 1 and a.quiz.quiz_id == parts[1]), None)
    number = _QUESTION_NO.search(message or "")
    if number and attempts:  # an explicit "question N" overrides the pinned question but stays on the pinned attempt
        a = pinned or attempts[0]
        n = int(number.group(1))
        if 1 <= n <= len(a.quiz.questions):
            return _record(sess, a, [n - 1], f"q:{a.quiz.quiz_id}:{a.quiz.questions[n - 1].id}")
        return StudyContext("quiz", _attempt_header(a) + f"\nThere is no question {n}: this quiz has {len(a.quiz.questions)} questions.",
                            f"quiz:{a.quiz.quiz_id}")
    if _REVISION.search(message or "") and an.overview(sess).has_data:
        if not attempts:
            return StudyContext("quiz", revision_text(sess))
        return _record(sess, attempts[0], _missed(attempts[0])[:3], f"quiz:{attempts[0].quiz.quiz_id}", revision_text(sess))
    if pinned is not None:
        if parts[0] == "q" and len(parts) == 3:
            for i, q in enumerate(pinned.quiz.questions):
                if q.id == parts[2]:
                    return _record(sess, pinned, [i], focus_ref)
        missed = _missed(pinned)
        return _record(sess, pinned, missed or list(range(len(pinned.quiz.questions))), f"quiz:{pinned.quiz.quiz_id}")
    if not attempts:
        return None
    target = next((a for a in attempts if _missed(a)), None)
    if target is None or (_MY_QUIZ.search(message or "") is None and target is not attempts[0]):
        target = attempts[0]
    missed = _missed(target)
    note = "" if missed else "No question in this attempt was answered incorrectly."
    return _record(sess, target, missed or list(range(len(target.quiz.questions))), f"quiz:{target.quiz.quiz_id}", note)


# ---------------------------------------------------------------- coding record
def coding_context(sess: SessionData) -> StudyContext | None:
    ws = current_workspace(sess)
    if ws is None:
        return None
    p, ev = ws.problem, ws.last
    draft = ws.drafts.get(ws.language, "")
    lines = [f"Coding challenge “{p.title}” — topic {p.topic}, {p.difficulty}, language {ws.language}, "
             f"{'code completion' if p.kind == 'completion' else 'full program'}.",
             f"Statement: {p.statement}"]
    for label, value in (("Input format", p.input_format), ("Output format", p.output_format), ("Constraints", p.constraints),
                         ("Sample input", p.sample_input), ("Sample output", p.sample_output)):
        if value:
            lines.append(f"{label}: {value}")
    submitted = ws.last_code
    differs = bool(ev) and draft.strip() != submitted.strip() and bool(draft.strip())
    if ev:
        lines.append(f"Student's last submitted code:\n{submitted[:MAX_CODE_IN_RECORD]}")
        if differs:
            lines.append(f"Student's current unsubmitted draft:\n{draft[:MAX_CODE_IN_RECORD]}")
        if ev.executed:
            lines.append(f"Sandbox execution of the last submission: {ev.passed} of {ev.total} tests passed (verdict {ev.verdict}).")
            for t in ev.tests:
                if not t.hidden and t.status != "passed":
                    lines.append(f"Sample test {t.index}: {t.status}. Expected {t.expected!r}, got {t.actual!r}. {t.detail}")
        else:
            lines.append(f"The last submission was NOT executed. Verdict from static analysis / AI review only: {ev.verdict}.")
        st = ev.static
        if st.syntax_ok is False:
            lines.append(f"Static analysis syntax problem: {st.syntax_error}")
        if st.issues or st.signals:
            lines.append("Static analysis notes (heuristic): " + "; ".join(st.issues + st.signals))
        if ev.ai:
            r = ev.ai
            lines.append("Earlier AI review (advisory, may be wrong): " + " ".join(filter(None, [
                r.summary, "Logic issues: " + "; ".join(r.logic_issues) if r.logic_issues else "",
                "Missed edge cases: " + "; ".join(r.edge_cases_missed) if r.edge_cases_missed else "",
                f"Time {r.time_complexity}." if r.time_complexity else "", f"Space {r.space_complexity}." if r.space_complexity else ""])))
    else:
        lines.append("The student has not submitted a solution yet." +
                     (f" Current editor draft:\n{draft[:MAX_CODE_IN_RECORD]}" if draft.strip() else ""))
    revealed = ws.solution_unlocked and bool(sess.indexes.get("solution_shown"))
    if revealed:
        lines.append(f"Reference solution (the student has chosen to reveal it):\n{p.solution[:MAX_CODE_IN_RECORD]}")
    else:
        lines.append("The reference solution and hidden tests are deliberately withheld from you.")
    return StudyContext("coding", "\n".join(lines), "coding", [], [p.topic], unlocked=ws.solution_unlocked,
                        executed=ev.executed if ev else None, passed=f"{ev.passed}/{ev.total}" if ev and ev.executed else "",
                        draft_differs=differs)


# ---------------------------------------------------------------- choices for the "context" selector
def focus_choices(sess: SessionData) -> list[tuple[str, str]]:
    out = [("Auto-detect from my message", "auto"), ("No quiz or code context", "none")]
    ws = current_workspace(sess)
    if ws is not None:
        out.append((f"💻 My coding challenge: {ws.problem.title[:60]}", "coding"))
    attempts = an.submitted_attempts(sess)[::-1]
    for a in attempts[:3]:
        out.append((f"📝 Quiz mistakes: {a.quiz.title[:60]}", f"quiz:{a.quiz.quiz_id}"))
    for a in attempts[:2]:
        for i, q in enumerate(a.quiz.questions, 1):
            status = next(x.status for x in a.result.items if x.question_id == q.id)
            icon = {"correct": "✔", "partial": "◐", "incorrect": "✘", "unanswered": "○"}[status]
            short = " ".join(q.question.split())[:55]
            tag = a.quiz.title[:24]
            out.append((f"{icon} Q{i} ({tag}): {short}", f"q:{a.quiz.quiz_id}:{q.id}"))
    return out
