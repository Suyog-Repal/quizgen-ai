"""Builders and test doubles for coding tests. FakeSandbox only exists to test evaluator LOGIC; real isolation is Docker."""
import json

from backend.code_sandbox import RunResult, Sandbox
from models.coding_models import BLANK

SOLUTION = "n = int(input())\nprint(n * 2)"
STARTERS = {"python": "n = int(input())\n# TODO\n", "cpp": "#include <iostream>\nint main(){ return 0; }\n",
            "java": "public class Main { public static void main(String[] a){} }\n"}


def problem_payload(**kw):
    d = {"title": "Double it", "statement": "Read an integer n from input and print twice its value, on one line.",
         "input_format": "One integer n", "output_format": "One integer", "constraints": "-1000 <= n <= 1000",
         "sample_input": "4", "sample_output": "8", "explanation": "4 doubled is 8.", "difficulty": "Easy", "topic": "Arrays",
         "tests": [{"input": "0", "expected_output": "0"}, {"input": "-3", "expected_output": "-6"}, {"input": "1000", "expected_output": "2000"}],
         "solution": SOLUTION, "starter_code": STARTERS}
    d.update(kw)
    return d


def completion_payload(**kw):
    d = problem_payload(title="Fill the doubling", code=f"n = int(input())\nprint({BLANK})", accepted_completions=["n * 2", "2 * n", "n + n"])
    d.pop("starter_code")
    d.pop("solution")
    d.update(kw)
    return d


def output_q(**kw):
    d = {"subtype": "output_prediction", "question": "What does this Python program print when it runs?",
         "code": "for i in range(3):\n    print(i * 2)", "options": [], "correct_answer": "0\n2\n4",
         "explanation": "The loop prints 0, 2 and 4, each on its own line.", "difficulty": "Easy", "topic": "Arrays", "marks": 1}
    d.update(kw)
    return d


def mcq_q(i=1, **kw):
    texts = ["Which statement correctly describes how a Python list stores its items in memory?",
             "What is the time complexity of reading an element of an array by its index position?",
             "Which loop construct guarantees at least one execution of its body before the test?"]
    d = {"subtype": "programming_mcq", "question": texts[(i - 1) % 3], "code": "", "options": ["Contiguous references", "A linked chain", "A hash of keys", "A sorted tree"],
         "correct_answer": "A", "explanation": "Lists hold contiguous references to objects.", "difficulty": "Easy", "topic": "Arrays", "marks": 1}
    d.update(kw)
    return d


def debug_q(**kw):
    d = mcq_q(2, subtype="debugging", question="This loop should print 1 to 3 but misses the last number; what fixes it?",
              code="for i in range(1, 3):\n    print(i)", options=["range(1, 4)", "range(0, 3)", "range(3)", "range(1, 2)"],
              correct_answer="A", explanation="range excludes its stop value, so use range(1, 4).")
    d.update(kw)
    return d


class FakeSandbox(Sandbox):
    """Runs nothing for real: maps (language, code, stdin) to a canned RunResult through `handler`."""

    def __init__(self, handler=None, langs=("python", "cpp", "java")):
        self.handler, self.langs, self.runs = handler or (lambda l, c, i: RunResult(stdout="")), set(langs), []

    def available(self, language):
        return language in self.langs

    def run(self, language, code, stdin, timeout_s=5.0):
        self.runs.append((language, code, stdin))
        return self.handler(language, code, stdin)


def doubling_handler(lang, code, stdin):
    """Pretends to be a correct interpreter for the 'double it' problem."""
    if "BAD" in code:
        return RunResult(stdout="wrong\n", exit_code=0)
    if "LOOP" in code:
        return RunResult(timed_out=True, exit_code=124)
    if "COMPILE" in code:
        return RunResult(stderr="error: expected ';'", exit_code=125, compile_error=True)
    if "CRASH" in code:
        return RunResult(stderr="Traceback ... ZeroDivisionError", exit_code=1)
    return RunResult(stdout=f"{int(stdin.strip() or 0) * 2}\n", exit_code=0)


def trace_json(**outputs):
    return json.dumps({"traces": [{"id": k, "output": v} for k, v in outputs.items()]})
