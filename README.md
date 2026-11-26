---
title: QuizGen AI
emoji: 📝
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12.12"
app_file: app.py
pinned: false
short_description: Quizzes, coding practice and a tutor from your notes
---

# QuizGen AI

## 1. Project overview
QuizGen AI turns a student's own study material into personalised quizzes, coding practice, performance analytics and a tutor
chat. It is a single Gradio application: models run on external APIs (Groq and Google Gemini), so it needs no GPU. Everything a
student uploads or does lives only in their browser session.

## 2. Features
| Area | What works | How it was checked |
|---|---|---|
| Learner profile, dashboard, settings | level, language, goal, explanation style; connection tests; session reset | tests, browser |
| Study material | multiple PDFs, cleaning, chunking, manual syllabus, retrieval explorer | tests, live, browser |
| Quizzes | MCQ, true/false, fill-in, short answer; practice and timed exam modes; mark for review | tests, live (Groq), browser |
| Evaluation | scoring, explanations with sources, retry of wrong questions, improvement tracking, AI-assisted short answers | tests, live, browser |
| Coding | coding quizzes, problems, code completion, editor, static analysis and AI review | tests, live, browser |
| Analytics | charts, topic analysis, learning progress, CSV and PDF export | tests, browser |
| AI Study Assistant | chat over your material with citations, follow-ups, quiz and coding help | tests, live, browser |

**Not available or not verified**
- Running student code: **off by default**. A Docker sandbox exists but has never been tested on a real Docker host.
- Scanned (image-only) PDFs: no OCR.
- Accounts or saved history: nothing survives the session.
- AI interviews: not part of this version.

## 3. Technology stack
Python 3.12 · Gradio 6 · Pydantic · PyMuPDF (PDF reading and report writing) · FAISS (CPU) · Gemini embeddings ·
Groq and Gemini language models · Plotly · pytest.

## 4. Architecture
```
app.py                 entry point, theme, server settings
config.py              environment variables, limits, log redaction
hf_space.py            optional ZeroGPU compatibility (off unless enabled)
frontend/              Gradio pages and HTML/chart rendering (no business rules)
backend/               PDF, RAG, quiz, evaluation, coding, analytics, export, assistant
providers/             one interface over Groq and Gemini with typed errors
models/                Pydantic data models
prompts/               every prompt as a text file
tests/                 offline tests plus live API tests
```
Each browser session gets an isolated server-side `SessionData` object. The browser never receives answer keys, hidden test
cases or reference solutions before they are meant to be shown.

## 5. RAG pipeline
PDF → text cleaning (headers, footers, hyphenation, page numbers) → unit and topic detection → overlapping chunks with page,
unit and topic metadata → Gemini embeddings (`EMBEDDING_DIM`, cached per session) → per-session FAISS index (cosine) →
filtered top-k retrieval → labelled context `[S1] file, p.N, unit, topic` within a character budget. Sentences that look like
instructions to an AI are removed before any passage is sent to a model. Page numbers and file names shown to students always
come from this metadata, never from the model.

**Quiz generation.** Questions are requested in batches of up to 5. Every question is checked individually (format, distinct
options, difficulty, cited passage exists and supports it) and then by an AI consistency review. Questions that pass are kept and
only the missing number is requested again. If the requested count still cannot be reached, the quiz is shorter and says so; a
question that failed a check is never shown. Scoring is plain Python.

**Study assistant.** Each answer is labelled (from your material, partly, not source-verified, not found, general knowledge, or
based on your quiz/code record). Citation labels that do not exist are deleted, and each cited sentence is compared with the
wording of its passage; doubtful ones are flagged. "My study material only" never answers from general knowledge. Only a bounded
slice of recent conversation is sent to the model.

## 6. AI provider configuration
`LLM_PROVIDER` selects the default (`groq` or `gemini`); quiz and chat pages can switch per request. Embeddings always use
Gemini, so `GEMINI_API_KEY` is required for anything involving uploaded material. Model IDs change over time: use
**Settings → Test connection** to list what your key can use, then set `GROQ_MODEL` / `GEMINI_MODEL`. Free tiers have limits
(for example 8,000 tokens per minute for `openai/gpt-oss-120b` on Groq, and a small daily request quota for Gemini). When a
limit is hit the app shows a message and keeps working.

## 7. Local installation
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows        (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # add requirements-dev.txt to run tests
copy .env.example .env            # Linux/macOS: cp .env.example .env ; then add your keys
python app.py                     # http://localhost:7860 (honours PORT)
```

## 8. Environment variables
| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY` | empty | secrets; Gemini is needed for embeddings |
| `LLM_PROVIDER` | `groq` | default language model provider |
| `GROQ_MODEL`, `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL` | see `.env.example` | model IDs |
| `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `EMBEDDING_DIM`, `MAX_CONTEXT_CHARS` | 5, 1000, 120, 768, 12000 | retrieval |
| `QUIZ_REVIEW`, `AI_SHORT_ANSWER_GRADING`, `MAX_LLM_RETRIES` | true, true, 2 | quality checks |
| `CHAT_HISTORY_MESSAGES`, `CHAT_HISTORY_CHARS`, `CHAT_CONTEXT_CHARS`, `CHAT_MAX_TOKENS` | 8, 5000, 8000, 2500 | chat limits |
| `MAX_PDF_MB`, `MAX_PDF_PAGES` | 25, 400 | upload limits |
| `MAX_SESSION_DOCUMENTS`, `MAX_SESSION_CHUNKS`, `MAX_SESSIONS`, `SESSION_TTL_MINUTES` | 10, 2000, 300, 120 | memory protection |
| `CODE_EXECUTION` | `off` | `auto` enables the untested Docker sandbox when Docker is present |
| `ZEROGPU_PLACEHOLDER` | unset | only for hosting on Hugging Face ZeroGPU (see below) |
| `PORT`, `LOG_LEVEL` | 7860, INFO | server |

## 9. Test commands
```bash
pip install -r requirements-dev.txt
python -m pytest tests -q --ignore=tests/test_live_integration.py   # offline, no keys or network needed
python -m pytest tests/test_live_integration.py -q -rs              # real API calls; uses your quota
```
Offline tests use test doubles for the models and embeddings. Live tests skip when a provider's quota is exhausted, so read the
skip reasons before concluding that something works.

## 10. Hugging Face Spaces deployment
**Check hosting eligibility first** (rules as of November 2026, from the Hugging Face docs):
- Creating a Gradio Space on **CPU Basic requires a paid plan** (PRO for personal accounts).
- A free account in good standing (verified email, older than 30 days) can host up to **2 Gradio Spaces on ZeroGPU**.

Choose one:
- **ZeroGPU (free).** Select ZeroGPU hardware and add the Space **variable** `ZEROGPU_PLACEHOLDER` = `true`. ZeroGPU refuses to
  start an app without a `@spaces.GPU` function; the variable registers one that is never called. This app does not use the GPU,
  so decide whether you are comfortable hosting it this way. *This route has not been tried on a live Space.*
- **CPU Basic.** Needs a paid plan. Leave `ZEROGPU_PLACEHOLDER` unset. Nothing in this project requires it or enables billing.

**Secrets** (Space → Settings → Variables and secrets → *New secret*): `GROQ_API_KEY`, `GEMINI_API_KEY`. Never put keys in files.

**Upload** (after committing). `git archive` contains only committed files, so `.env` cannot be uploaded by accident:
```powershell
git archive --format=tar -o ..\quizgen-release.tar HEAD
git clone https://huggingface.co/spaces/<user>/<space> ..\quizgen-space
tar -xf ..\quizgen-release.tar -C ..\quizgen-space
cd ..\quizgen-space
git add -A
git commit -m "Deploy QuizGen AI"
git push            # password = a Hugging Face access token with write permission
```
Then watch the build log and run the checklist: Settings → Test connection, upload a PDF, generate a quiz, ask the assistant,
export a report.

**Hosting behaviour.** Disk is not persistent and free Spaces sleep when unused; both only clear session data, which is
temporary by design. A **public** Space lets every visitor spend your API quota: consider making it private.

## 11. Known limitations
- Session-only storage: documents, results and chat disappear on restart, after `SESSION_TTL_MINUTES`, or after the tab closes.
- The quiz checks reduce but cannot remove wrong or weak questions; a quiz can be shorter than requested.
- Citation checking compares wording, not meaning, and cannot check answers written in a language other than the source.
- Follow-up and intent detection uses word lists (English, Hindi, Marathi, Hinglish, Spanish, French, German), not full
  language understanding. The context selector can pin a quiz question or coding challenge.
- Prompt-injection filtering recognises common English phrasings only.
- Code is not executed by default, so coding verdicts are AI assessments and labelled as such.
- Times are shown in the server's time zone (UTC on Hugging Face).
- Hindi and Marathi display correctly in the PDF report, but copying or searching that text in a PDF viewer can give wrong
  letters in places. The CSV exports keep the exact text.

## 12. Security considerations
- API keys are read from environment variables, never shown in the UI, redacted from logs and chat, and `.env` is git-ignored.
- Per-session isolation; expired, evicted and closed sessions delete their exported files; uploaded PDFs are deleted from the
  server after reading.
- Uploads are limited by size, page count, documents and passages per session; `/monitoring` is disabled.
- Student code is never executed in the application process.
- Answers from the model are stripped of images, raw HTML and clickable links; CSV exports neutralise spreadsheet formulas.
- There is **no login**: anyone who can open the app can use it and its API endpoints, spending your quota. Keep the Space
  private if that matters.
