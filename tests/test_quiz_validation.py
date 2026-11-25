import json

import pytest

from backend.quiz_validator import QuizValidationError, parse_json, validate_quiz_payload
from models.document_models import Chunk, SourceRef
from quiz_helpers import fill, mcq, short, tf

CHUNK = Chunk(chunk_id="d-c0", doc_id="d", file_name="a.pdf", page_start=3, page_end=3, unit="Unit 1: Searching", topic="Binary Search",
              text="Binary search repeatedly halves a sorted array to locate a target value. Linear search scans each element in order "
                   "and needs no sorted input. Merge sort runs in O(n log n) time. Quick sort picks a pivot and partitions the array "
                   "so smaller elements go left and larger elements go right.")
SOURCES = {"S1": SourceRef(label="S1", chunk_id="d-c0", file_name="a.pdf", page=3, unit=CHUNK.unit, topic=CHUNK.topic)}
CHUNKS = {"S1": CHUNK}


def check(items, n=None, **kw):
    kw.setdefault("want_type", "mixed")
    kw.setdefault("want_difficulty", "Mixed")
    kw.setdefault("grounded", True)
    return validate_quiz_payload(json.dumps({"questions": items}), n=n or len(items), sources=SOURCES, chunks=CHUNKS, **kw)


def errors_for(items, **kw):
    with pytest.raises(QuizValidationError) as e:
        check(items, **kw)
    return " | ".join(e.value.errors)


def test_valid_mixed_quiz_passes_and_assigns_ids_and_sources():
    qs = check([mcq(1), tf(2), fill(), short()])
    assert [q.id for q in qs] == ["q1", "q2", "q3", "q4"]
    assert qs[0].source.page == 3 and qs[0].source.file_name == "a.pdf" and qs[0].source.chunk_id == "d-c0"


def test_model_supplied_ids_and_topic_are_overridden_by_trusted_metadata():
    q = check([mcq(1, id="evil", topic="Made Up Topic")])[0]
    assert q.id == "q1" and q.topic == "Binary Search" and q.unit == "Unit 1: Searching"


def test_parse_json_variants():
    assert parse_json('```json\n{"questions": []}\n```')["questions"] == []
    assert parse_json('Here you go: {"questions": [{"a": 1}]} thanks')["questions"] == [{"a": 1}]
    assert parse_json('[{"a": 1}]')["questions"] == [{"a": 1}]
    for bad in ["", "not json", '{"foo": 1}', '{"questions": "x"}', '{"questions": [1,']:
        with pytest.raises(QuizValidationError):
            parse_json(bad)


def test_mcq_rules():
    assert "exactly 4 options" in errors_for([mcq(options=["a", "b", "c"])])
    assert "different" in errors_for([mcq(options=["Binary search", "binary search!", "x", "y"])])
    assert "single letter" in errors_for([mcq(correct_answer="E")])
    linear_expl = "Linear search scans each element in order, so it needs no sorted input."
    assert check([mcq(correct_answer="b)", explanation=linear_expl)])[0].correct_answer == "B"
    assert check([mcq(correct_answer="Binary search")])[0].correct_answer == "A"  # full option text accepted
    assert check([mcq(options=["A) Binary search", "B) Linear search", "C) Bubble sort", "D) Hashing"])])[0].options[0] == "Binary search"


def test_true_false_and_fill_and_short_rules():
    assert "True or False" in errors_for([tf(correct_answer="maybe")])
    assert check([tf(correct_answer="false")])[0].correct_answer == "False"
    assert "____" in errors_for([fill(question="Merge sort runs in n log n time on an array.")])
    assert "does not appear in cited source" in errors_for([fill(correct_answer="O(n^3)")])
    assert "key_points" in errors_for([short(key_points=["only one"])])


def test_missing_fields_difficulty_marks_explanation():
    assert "explanation" in errors_for([mcq(explanation="")])
    assert "difficulty" in errors_for([mcq(difficulty="Impossible")])
    assert "marks" in errors_for([mcq(marks=0)]) and "marks" in errors_for([mcq(marks="lots")])
    assert "type" in errors_for([mcq(type="essay")])
    assert "question text" in errors_for([mcq(question="Hi")])


def test_requested_type_and_difficulty_enforced():
    assert "type must be 'mcq'" in errors_for([tf()], want_type="mcq")
    assert "difficulty must be Hard" in errors_for([mcq()], want_difficulty="Hard")


def test_count_and_duplicates():
    assert "Expected 3 questions but got 2" in errors_for([mcq(1), tf(2)], n=3)
    assert len(check([mcq(1), tf(2), fill()], n=2)) == 2  # surplus questions are trimmed
    dup = mcq(1)
    assert "duplicates question 1" in errors_for([dup, dict(dup)])


def test_grounding_source_label_and_content_checks():
    assert "source must be one of S1" in errors_for([mcq(source="S9")])
    assert "source must be one of S1" in errors_for([mcq(source="")])
    off_topic = mcq(question="Which organelle produces most cellular energy in eukaryotes?",
                    options=["Mitochondrion", "Ribosome", "Nucleus", "Golgi body"], explanation="Mitochondria generate ATP in cells.")
    assert "does not match the content of its cited source" in errors_for([off_topic])


def test_ungrounded_mode_needs_no_source():
    qs = check([mcq(source="")], grounded=False)
    assert qs[0].source is None and qs[0].topic == "Binary Search"


def test_all_problems_reported_together_for_repair():
    msg = errors_for([mcq(options=["a"]), tf(correct_answer="x")])
    assert "Question 1" in msg and "Question 2" in msg


@pytest.mark.parametrize("raw,clean", [
    ("Binary search halves the array, as described in S1.", "Binary search halves the array."),
    ("Linear search scans each element, per S2.", "Linear search scans each element."),
    ("Merge sort runs in O(n log n) time, as stated in S3.", "Merge sort runs in O(n log n) time."),
    ("The pivot partitions the array (S4).", "The pivot partitions the array."),
    ("Linear search needs no sorted input [S2].", "Linear search needs no sorted input."),
    ("Quick sort partitions around a pivot, according to S4.", "Quick sort partitions around a pivot."),
    ("Bits like TS1 or S100 or CSS3 are untouched.", "Bits like TS1 or S100 or CSS3 are untouched."),
])
def test_internal_source_labels_are_removed_from_student_text(raw, clean):
    from backend.quiz_validator import strip_source_labels
    assert strip_source_labels(raw) == clean


def test_labels_stripped_from_question_option_and_explanation_fields():
    q = check([mcq(1, explanation="Binary search halves the sorted range each step, as described in S1.")])[0]
    assert "S1" not in q.explanation and q.explanation.endswith("each step.")


# ---------------- Part A: consistency / quality checks ----------------
def test_explanation_that_contradicts_the_key_is_rejected():
    msg = errors_for([mcq(correct_answer="B")])  # key says Linear search, explanation describes binary search
    assert "explanation appears to describe option A, not the keyed answer B" in msg
    assert check([mcq(correct_answer="A")])  # consistent version is accepted


def test_explanation_may_mention_other_options_without_being_flagged():
    q = mcq(correct_answer="A", explanation="Binary search halves the range each step, unlike linear search which scans every element.")
    assert check([q])[0].correct_answer == "A"


@pytest.mark.parametrize("bad", ["All of the above", "None of the above", "Both A and B", "A and C"])
def test_ambiguous_options_rejected(bad):
    assert "ambiguous" in errors_for([mcq(options=["Binary search", "Linear search", "Bubble sort", bad])])


def test_keyed_answer_must_be_supported_by_the_cited_source():
    unsupported = mcq(question="Which technique halves a sorted array each step to find a target value?",
                      options=["Radix trie lookup", "Interpolation hashing scheme", "Cuckoo filtering method", "Bloom tree pruning"],
                      correct_answer="A", explanation="A radix trie lookup halves the sorted array each step.")
    assert "not supported by the cited source" in errors_for([unsupported])


def test_short_answer_model_answer_must_be_supported_by_source():
    bad = short(correct_answer="Photosynthesis converts sunlight into chemical energy inside chloroplasts of plant leaves.",
                question="Explain how quick sort partitions an array around a pivot element.")
    assert "not supported by the cited source" in errors_for([bad])


def test_raw_newlines_inside_json_strings_are_tolerated():
    """Real models sometimes put an actual newline inside a JSON string; strict parsers reject it."""
    raw = '{"questions": [{"a": "line one\nline two"}]}'
    assert parse_json(raw)["questions"][0]["a"] == "line one\nline two"


def test_keyed_option_must_be_distinguishable_in_the_source_not_just_share_a_common_word():
    """Regression from a real run: 'Heap Sort' was keyed for a merge-sort source because both contain 'sort'."""
    q = mcq(1, question="Which algorithm guarantees O(n log n) time without extra merging steps on a sorted array target?",
            options=["Merge Sort", "Quick Sort", "Heap Sort", "Binary Search"], correct_answer="C",
            explanation="Heap sort builds a heap and extracts the maximum repeatedly, guaranteeing O(n log n).")
    assert "does not appear in the cited source" in errors_for([q])
    grounded = mcq(1, options=["Merge Sort", "Quick Sort", "Heap Sort", "Binary Search"], correct_answer="A",
                   explanation="Merge sort divides the array and merges the halves in O(n log n) time.")
    assert check([grounded])[0].correct_answer == "A"                           # an option that IS in the source is accepted


@pytest.mark.parametrize("options", [
    ["(rear + 1) % n", "(rear - 1) % n", "(rear * 1) % n", "rear % n"], ["O(n)", "O(n!)", "O(n^2)", "O(1)"],
    ["a == b", "a != b", "a <= b", "a >= b"], ["i++", "i--", "++j", "j"]])
def test_options_differing_only_in_operators_are_distinct(options):
    from backend.quiz_validator import option_key
    assert len({option_key(o) for o in options}) == 4


@pytest.mark.parametrize("a,b", [("Binary search", "binary search."), ("n + 1", "n+1"), ("`O(n)`", "O(n)"), ("Stack ;", "stack")])
def test_cosmetic_differences_still_count_as_the_same_option(a, b):
    from backend.quiz_validator import option_key
    assert option_key(a) == option_key(b)
