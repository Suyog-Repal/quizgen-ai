"""Builders for quiz tests. StubProvider is a test double for BaseProvider that replays canned model output;
it exists only to test generation/validation logic offline. Live tests use the real providers."""
import json

from providers.base_provider import BaseProvider


class StubProvider(BaseProvider):
    name = "stub"

    def __init__(self, outputs):
        self.api_key, self.model = "x", "stub-model"
        self.outputs, self.calls = list(outputs), []

    def generate(self, prompt, system="", json_mode=False, temperature=0.4, max_tokens=4096):
        self.calls.append({"prompt": prompt, "system": system, "json_mode": json_mode, "max_tokens": max_tokens})
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, str) else json.dumps(out)

    def list_models(self):
        return ["stub-model"]


MCQ_TEXTS = [
    "Which technique halves a sorted array each step to find a target value?",
    "What does binary search compare with the target value at every step?",
    "What does binary search discard after comparing the middle element with the target?",
    "Which property must an array have before binary search can locate a target value?",
    "How much of the remaining range does binary search discard on each step of a sorted array?",
    "Why does binary search find a target value faster than scanning every element in turn?",
]


def mcq(i=1, source="S1", **kw):
    d = {"type": "mcq", "question": MCQ_TEXTS[(i - 1) % len(MCQ_TEXTS)],
         "options": ["Binary search", "Linear search", "Bubble sort", "Hashing"], "correct_answer": "A",
         "explanation": "Binary search discards half of the remaining range each step.", "difficulty": "Easy",
         "topic": "Binary Search", "unit": "Unit 1: Searching", "marks": 1, "source": source}
    d.update(kw)
    return d


TF_TEXTS = [
    "Linear search requires the array to be sorted before it can find a target element.",
    "Binary search needs a sorted array to locate a target value correctly.",
    "Linear search scans each element in order until the target element is found.",
]


def tf(i=1, source="S1", **kw):
    d = {"type": "true_false", "question": TF_TEXTS[(i - 1) % len(TF_TEXTS)],
         "correct_answer": "False", "explanation": "Linear search scans each element in order and needs no sorted input.",
         "difficulty": "Easy", "topic": "Linear Search", "unit": "Unit 1: Searching", "marks": 1, "source": source}
    d.update(kw)
    return d


def fill(source="S1", **kw):
    d = {"type": "fill_blank", "question": "Merge sort runs in ____ time on an array of n elements.", "correct_answer": "O(n log n)",
         "accepted_answers": ["n log n"], "explanation": "Merge sort divides the array and merges in O(n log n) time.",
         "difficulty": "Medium", "topic": "Merge Sort", "unit": "Unit 2: Sorting", "marks": 1, "source": source}
    d.update(kw)
    return d


def short(source="S1", **kw):
    d = {"type": "short_answer", "question": "Explain how quick sort partitions an array around a pivot element.",
         "correct_answer": "Quick sort picks a pivot and partitions the array so smaller elements go left and larger go right.",
         "key_points": ["pivot", "partition", "smaller", "larger"], "explanation": "Quick sort partitions around a pivot, then recurses.",
         "difficulty": "Hard", "topic": "Quick Sort", "unit": "Unit 2: Sorting", "marks": 2, "source": source}
    d.update(kw)
    return d
