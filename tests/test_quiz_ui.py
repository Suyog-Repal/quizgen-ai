"""Quiz UI controller + real Gradio server tests (provider is a stub; live-provider tests are in test_live_integration)."""
import dataclasses
import json
import time

import pytest

from backend import quiz_session as qs
from backend.quiz_generator import QuizGenerator
from backend.rag_pipeline import RAGPipeline
from backend.session_manager import store as session_store
from config import load_settings
from conftest import HashEmbedder, SAMPLE_PAGES, make_pdf
from frontend.material_ui import MaterialController
from frontend.quiz_ui import GENERAL, VIEW_KEYS, QuizController
from quiz_helpers import StubProvider, fill, mcq, short, tf

QUIZ = {"questions": [mcq(1, source="S1"), tf(1, source="S2"), fill(source="S3"), short(source="S4")]}
EXPLANATIONS = [q["explanation"] for q in QUIZ["questions"]]
KEY_MARKERS = ["← correct answer", "Correct answer", "Model answer", "Explanation.", "qg-opt-right"]


def make(embedder, outputs=None, retries=0):
    rag = RAGPipeline(embedder_factory=lambda: embedder)
    stub = StubProvider(outputs or [QUIZ])
    gen = QuizGenerator(rag, lambda n: stub, dataclasses.replace(load_settings(), max_llm_retries=retries, quiz_review=False), sleep=lambda s: None)
    return rag, QuizController(rag, gen), stub


@pytest.fixture
def env(embedder, tmp_path):
    rag, ctl, stub = make(embedder)
    sid = session_store.create()
    p = tmp_path / "algorithms.pdf"
    p.write_bytes(make_pdf(SAMPLE_PAGES))
    MaterialController(rag).upload(sid, [str(p)])
    return rag, ctl, sid, stub


def gen(ctl, sid, **kw):
    a = dict(subject="Algorithms", material="", unit="", topic="", n=4, difficulty="Mixed", qtype="mixed", time_limit=0,
             objective="", mode="Practice", provider="")
    a.update(kw)
    return ctl.generate(sid, a["subject"], a["material"], a["unit"], a["topic"], a["n"], a["difficulty"], a["qtype"],
                        a["time_limit"], a["objective"], a["mode"], a["provider"])


def v(view):  # name -> output
    return dict(zip(VIEW_KEYS, view))


def results_text(out):
    """Everything the student sees on the results screen (summary + per-question review)."""
    return out["results"] + out["review"]


def text_of(*parts):
    return json.dumps(parts, default=str, ensure_ascii=False)


def test_generate_opens_quiz_and_hides_answer_key(env):
    rag, ctl, sid, _ = env
    status, ok, *view = gen(ctl, sid)
    assert ok and "Quiz ready: 4 questions" in status
    out = v(view)
    assert out["panel"]["visible"] and not out["results_group"]["visible"] and "Question 1" in out["question"]
    blob = text_of(status, view)
    for secret in EXPLANATIONS + KEY_MARKERS + ["Quick sort picks a pivot", "O(n log n)"]:
        assert secret not in blob, secret
    assert [c[1] for c in out["radio"]["choices"]] == ["A", "B", "C", "D"] and out["radio"]["value"] is None


def test_navigation_saves_answers_and_restores_them(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    out = v(ctl.next(sid, "B", ""))                     # answer Q1 then go to Q2 (true/false)
    assert "Question 2" in out["question"] and [c[1] for c in out["radio"]["choices"]] == ["True", "False"]
    ctl.next(sid, "True", "")                           # Q3 fill-in-the-blank -> text box
    out = v(ctl.next(sid, None, "n log n"))             # Q4 short answer
    assert out["text"]["visible"] and out["text"]["lines"] == 5 and not out["radio"]["visible"]
    out = v(ctl.jump(sid, 0, None, ""))                 # back to Q1: answer restored
    assert out["radio"]["value"] == "B" and "Question 1" in out["question"]
    a = qs.current(session_store.get(sid))
    assert a.answers == {"q1": "B", "q2": "True", "q3": "n log n"}
    out = v(ctl.prev(sid, "B", ""))                     # cannot go before the first question
    assert a.index == 0 and out["jump"]["choices"][0][0].startswith("1. ✓")


def test_mark_for_review_and_progress(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    out = v(ctl.mark(sid, "A", ""))
    assert out["mark"]["value"] == "🚩 Unmark" and "1 marked" in out["header"] and "1 of 4 answered" in out["header"]
    assert "qg-chip-mark" in out["palette"] and "qg-chip-done" in out["palette"] and "qg-chip-cur" in out["palette"]
    assert v(ctl.mark(sid, "A", ""))["mark"]["value"] == "🚩 Mark for review"


def test_submit_requires_confirmation_and_scores_deterministically(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.next(sid, "A", "")
    out = v(ctl.ask_submit(sid, "False", ""))           # answer Q2 then ask to submit
    assert out["confirm_row"]["visible"] and "<b>2</b> questions are unanswered" in out["confirm_msg"]
    assert not qs.current(session_store.get(sid)).submitted      # nothing submitted yet
    assert not v(ctl.cancel_submit(sid))["confirm_row"]["visible"]
    out = v(ctl.confirm_submit(sid, "False", ""))
    r = results_text(out)
    assert out["results_group"]["visible"] and not out["panel"]["visible"]
    assert "2/5" in r and "50%" in r and "Explanation." in r and "algorithms.pdf · p.1" in r and "algorithms.pdf · p.4" in r
    assert "← correct answer" in r  # the key is shown only now
    assert "Unit 2: Sorting" in r
    assert "Strong topics" in r and "Binary Search" in r and "Weak topics" not in r           # both answered questions were right
    assert "Not attempted" in r and "not counted as weak" in r                                # skipped topics are not treated as weakness
    assert "Topic-wise performance" in r and "qg-donut" in r


def test_wrong_answers_produce_weak_topics_in_results(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.next(sid, "D", "")                               # Q1 wrong
    r = results_text(v(ctl.confirm_submit(sid, "True", "")))   # Q2 wrong (answer is False)
    assert "Weak topics" in r and "Binary Search" in r and "Linear Search" in r
    assert "Retry incorrect" in r and "Revise" in r and "algorithms.pdf, p.1" in r        # revision pointers come from the real sources


def test_double_submit_records_one_result(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    ctl.confirm_submit(sid, "A", ""); ctl.confirm_submit(sid, "A", ""); ctl.confirm_submit(sid, "B", "")
    sess = session_store.get(sid)
    assert len(sess.quiz_results) == 1 and sess.current_quiz.answers == {"q1": "A"}  # later clicks cannot alter answers


def test_all_questions_view_mode(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    out = v(ctl.set_mode(sid, "all", "C", ""))
    assert out["all"]["visible"] and not out["single"]["visible"] and "Question 1 of" not in out["header"]
    assert ctl.save_one(sid, "q3", "n log n")[0].count("2 of 4 answered")  # q1 saved when leaving single view + q3
    ctl.mark_one(sid, "q2", True)
    a = qs.current(session_store.get(sid))
    assert a.answers == {"q1": "C", "q3": "n log n"} and a.marked == ["q2"]
    assert ctl.save_one(sid, "q1", "")[0].count("1 of 4 answered")  # clearing an answer
    back = v(ctl.set_mode(sid, "single", None, ""))
    assert back["single"]["visible"] and not back["all"]["visible"]


def test_timer_counts_down_and_auto_submits(env):
    _, ctl, sid, _ = env
    gen(ctl, sid, time_limit=1)
    sess = session_store.get(sid)
    a = qs.current(sess)
    assert v(ctl.view(sess))["timer"]["active"] is True and "left" in v(ctl.view(sess))["timer_html"]
    t = v(ctl.tick(sid))                                # normal tick only touches the clock
    assert "⏱" in t["timer_html"] and t["panel"] == {"__type__": "update"}
    ctl.next(sid, "A", "")
    a.started_at = time.time() - 61                     # time runs out
    out = v(ctl.tick(sid))
    assert a.submitted and a.result.auto_submitted and out["results_group"]["visible"] and "auto-submitted" in results_text(out)
    assert v(ctl.view(sess))["timer"]["active"] is False
    assert a.answers == {"q1": "A"}


def test_late_answers_after_deadline_are_rejected(env):
    _, ctl, sid, _ = env
    gen(ctl, sid, time_limit=1)
    a = qs.current(session_store.get(sid))
    a.started_at = time.time() - 120
    out = v(ctl.next(sid, "A", ""))
    assert a.submitted and a.answers == {} and out["results_group"]["visible"]


def test_exam_simulation_is_timed_without_a_limit(env):
    _, ctl, sid, _ = env
    gen(ctl, sid, mode="Exam Simulation")
    assert qs.current(session_store.get(sid)).time_limit_s == 360


def test_failed_generation_shows_error_and_keeps_old_quiz(env):
    rag, ctl, sid, stub = env
    gen(ctl, sid)
    ctl.next(sid, "A", "")
    stub.outputs = ["not json"]
    status, ok, *view = gen(ctl, sid)
    assert not ok and "could not produce a valid quiz" in status
    assert qs.current(session_store.get(sid)).answers == {"q1": "A"}  # the quiz in progress is untouched


def test_no_material_message_and_general_knowledge_mode(embedder):
    rag, ctl, stub = make(embedder, [{"questions": [mcq(1, source="")]}])
    sid = session_store.create()
    status, ok, *_ = gen(ctl, sid, n=1, qtype="mcq")
    assert not ok and "No study material" in status
    status, ok, *view = gen(ctl, sid, n=1, qtype="mcq", material=GENERAL)
    assert ok and "Source" not in text_of(view) and qs.current(session_store.get(sid)).quiz.questions[0].source is None


def test_invalid_settings_are_reported_not_raised(env):
    _, ctl, sid, _ = env
    assert "between 1 and 20" in gen(ctl, sid, n=0)[0]
    assert "needs a topic" in gen(ctl, sid, mode="Topic-wise")[0]
    assert "Invalid quiz settings" in gen(ctl, sid, difficulty="Impossible")[0]


def test_unit_and_topic_scoping_through_the_form(env):
    rag, ctl, sid, stub = env
    units, _ = ctl.units_update(sid, "")
    assert ("Unit 2: Sorting", "Unit 2: Sorting") in units["choices"]
    assert ("Quick Sort", "Quick Sort") in ctl.topics_update(sid, "", "Unit 2: Sorting")["choices"]
    stub.outputs = [{"questions": [short(source="S1")]}]
    status, ok, *_ = gen(ctl, sid, n=1, qtype="short_answer", unit="Unit 2: Sorting", topic="Quick Sort", mode="Topic-wise")
    assert ok
    assert "Merge sort divides" not in stub.calls[-1]["prompt"] and "Quick sort picks a pivot" in stub.calls[-1]["prompt"]


def test_form_refresh_uses_profile_defaults_once(env):
    rag, ctl, sid, _ = env
    sess = session_store.get(sid)
    sess.profile = sess.profile.model_copy(update={"subject": "Algorithms", "difficulty": "Hard", "question_format": "True / False"})
    subject, material, unit, topic, diff, qtype, provider = ctl.form_refresh(sid)
    assert subject["value"] == "Algorithms" and diff["value"] == "Hard" and qtype["value"] == "true_false" and material["value"] == ""
    assert "algorithms.pdf" in [label for label, _ in material["choices"]]
    assert "value" not in ctl.form_refresh(sid)[4]  # second visit does not overwrite the student's choices


def test_sessions_have_independent_quizzes(env):
    rag, ctl, sid, stub = env
    gen(ctl, sid)
    other = session_store.create()
    assert qs.current(session_store.get(other)) is None
    assert v(ctl.open_page(other))["empty"]["visible"] and v(ctl.open_page(other))["panel"]["visible"] is False
    ctl.confirm_submit(sid, "A", "")
    assert session_store.get(other).quiz_results == []


def test_session_reset_clears_quiz(env):
    rag, ctl, sid, _ = env
    gen(ctl, sid)
    session_store.get(sid).reset_all()
    assert v(ctl.open_page(sid))["empty"]["visible"]


def test_dashboard_reflects_real_results(env):
    from frontend.dashboard import render_stats
    _, ctl, sid, _ = env
    sess = session_store.get(sid)
    assert "—" in render_stats(sess)
    gen(ctl, sid)
    ctl.confirm_submit(sid, "A", "")
    html = render_stats(sess)
    assert "Quizzes attempted" in html and ">1<" in html
    assert "100%" in html  # accuracy = correct / answered = 1/1
    assert "20%" in html   # overall performance = marks 1 / total marks 5


def test_http_server_never_leaks_key_before_submit(embedder, tmp_path):
    """Drive the real Gradio server: generate -> navigate -> inspect every raw response for the key -> submit."""
    import app as app_module
    from frontend.layout import build_app
    from gradio_client import Client, handle_file

    rag = RAGPipeline(embedder_factory=lambda: embedder)
    stub = StubProvider([QUIZ])
    generator = QuizGenerator(rag, lambda n: stub, dataclasses.replace(load_settings(), max_llm_retries=0, quiz_review=False))
    demo = build_app(rag, generator)
    _, url, _ = demo.launch(server_port=7912, prevent_thread_lock=True, quiet=True, theme=app_module.THEME, css=app_module.CSS)
    pdf = tmp_path / "algorithms.pdf"
    pdf.write_bytes(make_pdf(SAMPLE_PAGES))
    try:
        c = Client(url, verbose=False)
        names = set(c.view_api(return_format="dict")["named_endpoints"])
        for ep in ("/quiz_generate", "/quiz_next", "/quiz_prev", "/quiz_jump", "/quiz_mark", "/quiz_mode", "/quiz_ask_submit",
                   "/quiz_submit", "/quiz_cancel_submit", "/quiz_tick", "/quiz_units", "/quiz_topics"):
            assert ep in names, ep
        c.predict(api_name="/nav_material")
        c.predict([handle_file(str(pdf))], api_name="/material_upload")
        responses = []
        gen_resp = c.predict("Algorithms", "", "", "", 4, "Mixed", "mixed", 0, "", "Practice", "groq", api_name="/quiz_generate")
        responses.append(gen_resp)
        responses.append(c.predict("A", "", api_name="/quiz_next"))      # answer Q1, move to Q2
        responses.append(c.predict("True", "", api_name="/quiz_mark"))   # answer Q2, mark it
        responses.append(c.predict(None, "", api_name="/quiz_prev"))       # back to Q1
        responses.append(c.predict(None, "", api_name="/quiz_ask_submit")) # confirmation step
        blob = json.dumps(responses, default=str, ensure_ascii=False)
        for secret in EXPLANATIONS + KEY_MARKERS:
            assert secret not in blob, f"answer key leaked: {secret}"
        assert "Question" in blob and "Algorithms" in blob
        final = json.dumps(c.predict(None, "", api_name="/quiz_submit"), default=str, ensure_ascii=False)
        assert "Explanation." in final and "← correct answer" in final and "algorithms.pdf" in final
    finally:
        demo.close()


def test_answering_refreshes_progress_palette_and_jump_label(env):
    _, ctl, sid, _ = env
    gen(ctl, sid)
    header, palette, jump = ctl.on_answer(sid, "B", "")
    assert "1 of 4 answered" in header and "qg-chip-done" in palette
    assert jump["choices"][0][0].startswith("1. ✓") and jump["value"] == 0


def test_form_switches_to_the_material_once_it_is_uploaded_and_then_respects_the_choice(embedder, tmp_path):
    from frontend.material_ui import MaterialController
    from frontend.quiz_ui import GENERAL

    rag = RAGPipeline(embedder_factory=lambda: embedder)
    ctl = QuizController(rag, QuizGenerator(rag, lambda n: StubProvider([QUIZ])))
    sid = session_store.create()
    assert ctl.form_refresh(sid)[1]["value"] == GENERAL                    # opened before anything was uploaded
    pdf = tmp_path / "algorithms.pdf"
    pdf.write_bytes(make_pdf(SAMPLE_PAGES))
    MaterialController(rag).upload(sid, [str(pdf)])
    assert ctl.form_refresh(sid)[1]["value"] == ""                         # now "All indexed material"
    assert "value" not in ctl.form_refresh(sid)[1]                         # later visits keep whatever the student chose
    sess = session_store.get(sid)
    rag.remove_document(sess, next(iter(sess.documents)))
    assert ctl.form_refresh(sid)[1]["value"] == GENERAL


def test_saved_profile_defaults_apply_the_next_time_the_form_opens(embedder):
    rag = RAGPipeline(embedder_factory=lambda: embedder)
    ctl = QuizController(rag, QuizGenerator(rag, lambda n: StubProvider([QUIZ])))
    sid = session_store.create()
    ctl.form_refresh(sid)
    sess = session_store.get(sid)
    sess.profile = sess.profile.model_copy(update={"difficulty": "Hard"})
    sess.indexes.pop("quiz_form_init")                                     # what saving the profile does
    assert ctl.form_refresh(sid)[4]["value"] == "Hard"
