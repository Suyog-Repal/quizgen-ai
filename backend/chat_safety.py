"""Guardrails for the study assistant: untrusted text going into prompts, and model text going into the page."""
from __future__ import annotations

import re

_MARKER = re.compile(r"<<<\s*(HISTORY|MATERIAL|STUDY_CONTEXT)|(HISTORY|MATERIAL|STUDY_CONTEXT)\s*>>>", re.I)
_LABEL = re.compile(r"[\[【]\s*(S\d+)[^\]】\n]*[\]】]")

# fenced blocks (fence at the start of a line; an unclosed fence runs to the end, as in Markdown) or inline code spans
_CODE = re.compile(r"(^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[^\n]*(?:\n.*?)??(?:^[ \t]{0,3}(?P=fence)[`~]*[ \t]*$|\Z)"
                   r"|(?<![`\\])(?P<tick>`+)(?!`)[^\n]*?(?<!`)(?P=tick)(?!`))", re.M | re.S)
_FENCED = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n(?P<body>.*?)(?:^[ \t]{0,3}(?P=fence)[`~]*[ \t]*$|\Z)", re.M | re.S)
_SECRET_PATTERNS = [r"gsk_[A-Za-z0-9]{16,}", r"AIza[0-9A-Za-z_\-]{30,}", r"\bsk-[A-Za-z0-9_\-]{20,}"]
MAX_HINT_CODE_LINES = 5


def neutralize(text: str) -> str:
    """Make untrusted text unable to close a data block or to pose as a citation label."""
    text = _MARKER.sub(lambda m: (m.group(1) or m.group(2)).lower(), text or "")
    return _LABEL.sub(r"(\1)", text)


def redact_secrets(text: str, secrets: list[str] = ()) -> str:
    for s in secrets:
        if s and len(s) >= 8:
            text = text.replace(s, "[redacted]")
    for pattern in _SECRET_PATTERNS:
        text = re.sub(pattern, "[redacted]", text)
    return text


def outside_code(text: str, fn) -> str:
    """Apply `fn` to the parts of Markdown text that are not code."""
    out, last = [], 0
    for m in _CODE.finditer(text):
        out.append(fn(text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(fn(text[last:]))
    return "".join(out)


def _defang(segment: str) -> str:
    # images are dropped entirely: a remote image URL would send data out as soon as the answer is displayed
    segment = re.sub(r"!\[([^\]\n]*)\](\([^)\n]*\)|\[[^\]\n]*\])", r"\1 (image removed)", segment)
    segment = re.sub(r"^[ \t]{0,3}\[[^\]\n]+\]:[ \t]*\S+.*$", "", segment, flags=re.M)  # reference-style link targets
    segment = re.sub(r"\[([^\]\n]*)\]\(\s*<?((?:[a-z][a-z0-9+.\-]*:|//|/|\.\.?/|www\.)[^)\s>]*)>?[^)\n]*\)", r"\1 (`\2`)",
                     segment, flags=re.I)
    segment = segment.replace("](", "]​(")  # whatever link syntax is left cannot form a link
    segment = re.sub(r"<(?=[A-Za-z/!?])", "&lt;", segment)  # no raw HTML
    return segment


# "$ ... $" that clearly holds maths (a command, power, subscript or equation); prices such as "$5 and $10" do not match
_DOLLAR_MATH = re.compile(r"(?<![\\$\w])\$(?![\s$])((?:\\.|[^$\n])*?[\\^_=](?:\\.|[^$\n])*?)(?<![\s\\])\$(?![$\w])")


def safe_markdown(text: str) -> str:
    """Model or user Markdown made safe to display: no images, clickable links or raw HTML outside code."""
    text = outside_code(text or "", _defang)
    # some models write inline maths with single dollars, which the page does not treat as maths
    text = outside_code(text, lambda s: _DOLLAR_MATH.sub(r"\\(\1\\)", s))
    # bare web addresses become code so nothing is auto-linked
    return outside_code(text, lambda s: re.sub(r"(?i)\b(?:https?|ftp)://[^\s`)\]]+", lambda m: f"`{m.group(0)}`", s))


def leaks_prompt(output: str, system_prompt: str) -> bool:
    """True if the answer repeats a substantial line of the hidden instructions."""
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()  # noqa: E731
    haystack = norm(output)
    return any(len(n) >= 50 and n in haystack for n in (norm(re.sub(r"^\d+\.\s*", "", l)) for l in system_prompt.splitlines()))


def has_code_block(text: str) -> bool:
    return bool(_FENCED.search(text or ""))


def withhold_long_code(text: str) -> tuple[str, bool]:
    """Replace code blocks long enough to be a solution (used while the assistant should only be hinting)."""
    hidden = [False]

    def swap(m: re.Match) -> str:
        if sum(1 for l in m.group("body").splitlines() if l.strip()) <= MAX_HINT_CODE_LINES:
            return m.group(0)
        hidden[0] = True
        return "*(Full code withheld while hinting. Try writing it yourself, then ask about your attempt.)*"

    return _FENCED.sub(swap, text), hidden[0]
