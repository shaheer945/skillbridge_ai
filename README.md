# 🌉 SkillBridge AI — Explainable Placement Readiness Analyzer

Paste (or upload) a **resume** and a **job description**. SkillBridge AI
tells you how ready you are for that exact role — and, unlike a normal
resume checker, it **explains every number**: matched skills, missing
skills in priority order, category scores, resume-section scores, a
**14-day study plan** generated from your gaps, and **likely interview
questions** for those gaps. Downloadable report included.

**No API key. Runs fully locally.** Sample resume + JD are built in, so
the demo works in one click.

## Why this project is different

Most student projects are chatbots or single-model predictors. SkillBridge
is a **decision-support system for placements** with three ideas combined:

1. **Explainable ML** — TF-IDF + cosine similarity, but the final score is
   broken into visible parts with the exact formula on screen. An
   interviewer can ask "why 60?" and you can answer line by line.
2. **Weighted skill-gap scoring** — not all missing skills are equal.
   Skills the JD repeats, and core AI/ML skills, carry more weight, so the
   "learn this first" order is data-driven.
3. **Action output, not just a score** — the gap analysis generates a
   day-by-day 14-day plan and gap-based interview questions.

## Architecture

```
Resume (PDF/DOCX/TXT/paste) ─┐
                             ├─► Skill taxonomy extraction (45+ skills, aliases)
Job description (paste) ─────┤        │
                             │        ├─► Weighted skill-gap scoring ──┐
                             ├─► TF-IDF vectoriser (scikit-learn)      │
                             │        └─► Cosine similarity ───────────┤
                             └─► Resume section checks ────────────────┤
                                                                        ▼
                              Readiness = 50% skill match + 30% TF-IDF
                                          + 20% resume sections
                                                                        │
                              ┌─────────────────────────────────────────┤
                              ▼              ▼              ▼           ▼
                        Skill gap      Category chart  14-day plan  Questions
```

- `skillbridge.py` — pure core logic (taxonomy, TF-IDF, scoring, plan,
  questions, report). No UI code, fully unit-tested.
- `app.py` — Streamlit UI (upload/paste, charts, tabs, report download).
- `test_skillbridge.py` — 13 tests, run with pytest or plain python.

## How the ML works (easy English)

1. **TF-IDF** turns each document into numbers. A word gets a high score
   if it appears often in *this* document but rarely in general
   ("scikit-learn" matters; "the" does not). We use 1–2 word phrases, so
   "machine learning" counts as one strong signal.
2. **Cosine similarity** measures the angle between the resume vector and
   the JD vector. Same direction = 1.0 (same topic), unrelated = near 0.
   Resume-vs-JD scores are naturally low (different length and style), so
   we scale against 0.35 as an excellent real-world match.
3. **Skill extraction** uses a hand-built taxonomy of 45+ skills with
   aliases ("sklearn" = Scikit-learn, "JS" = JavaScript), matched on word
   boundaries so "Java" is not falsely found inside "JavaScript".
4. **Weighted scoring**: each JD skill's weight = category weight
   (AI/ML 1.3, Programming 1.2, Soft Skills 0.7…) × mention frequency.
   Skill score = matched weight ÷ total JD weight.
5. **Readiness** = 50% skill match + 30% TF-IDF similarity + 20% resume
   section completeness. The formula with your real numbers is shown in
   the app — that is the "explainable" part.
6. If scikit-learn is missing, a pure-Python TF-IDF fallback keeps the
   app running instead of crashing.

## Sample demo result (real output)

Sample resume vs sample AI/ML intern JD:

- **Readiness: 60/100** — "Good base — 2 focused weeks can make you ready"
- Weighted skill match **61.0**, TF-IDF cosine **0.134** (scaled 38.2),
  resume sections **91.4**
- Matched (16): Python, Machine Learning, NLP, Computer Vision,
  Scikit-learn, Model Deployment, SQL, Data Structures, Pandas, NumPy,
  REST API, Flask, Git, Communication, Teamwork, Problem Solving
- Missing (10, priority order): Deep Learning, TensorFlow, PyTorch,
  Data Analysis, Statistics, AWS, Docker, CI/CD, Testing, Agile
- Categories: Programming 100, Web 100, Soft Skills 100, AI/ML 62,
  Data 50, Tools 33, Cloud/DevOps 0

## Run locally (Mac)

Double-click **`run-skillbridge.command`** (first run installs everything
into a local `.venv`, 2–3 minutes). If macOS blocks it: right-click →
Open → Open.

Or manually:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Deploy free on Streamlit Cloud

1. Push this folder to a GitHub repo (public or private).
2. Go to https://share.streamlit.io → **New app**.
3. Pick the repo, branch `main`, main file `app.py`.
4. Deploy. `requirements.txt` is picked up automatically. No secrets or
   API keys are needed.
5. Put the live link on your CV next to the project name.

## Tests

```bash
python3 test_skillbridge.py     # 13/13, prints sample demo numbers
# or: python3 -m pytest test_skillbridge.py -v
```

## Resume bullet lines (copy-ready)

- Built **SkillBridge AI**, an explainable placement-readiness analyzer
  (Python, scikit-learn, Streamlit) that scores a resume against any job
  description using TF-IDF cosine similarity and weighted skill-gap
  analysis over a 45+ skill taxonomy — no API key, runs fully locally.
- Engineered an explainable scoring model (50% weighted skill match +
  30% TF-IDF similarity + 20% resume-section completeness) that shows the
  exact formula behind every score, with category charts and
  matched/missing skill breakdowns.
- Generated personalised 14-day study plans and gap-based interview
  questions from the analysis; supports PDF/DOCX resume upload and
  downloadable reports. 13 unit tests; deployed on Streamlit Cloud.

## Viva Q&A (20)

1. **What is TF-IDF?** Term Frequency × Inverse Document Frequency. It
   scores words that are frequent in one document but rare overall, so
   meaningful words like "pytorch" weigh more than "the".
2. **Why cosine similarity, not Euclidean distance?** Cosine measures
   direction/topic, not document length. A long resume and a short JD can
   still be about the same skills.
3. **Why n-gram range (1,2)?** So phrases like "machine learning" and
   "rest api" become single features, not two weak words.
4. **What is sublinear TF?** It uses 1+log(tf), so repeating a word 10
   times does not count 10× — it stops keyword stuffing.
5. **Why is the cosine score only 0.134 for a good match?** Resume and JD
   differ in length, style and vocabulary. In text matching, 0.1–0.35 is
   a real match; we scale against 0.35 and show both numbers honestly.
6. **How do you extract skills?** A taxonomy dictionary of 45+ skills
   with aliases, matched with word-boundary regex — so "Java" is not
   detected inside "JavaScript" (there is a unit test for this).
7. **Why weighted scoring?** A JD repeating "Docker" three times wants
   Docker more than a skill mentioned once. Category weights also make
   core AI/ML skills matter more than soft skills.
8. **Explain your readiness formula.** 50% weighted skill match (most
   direct signal), 30% TF-IDF similarity (overall language/topic fit),
   20% resume section completeness (presentation quality).
9. **Is this supervised learning?** No labels are needed — TF-IDF and
   cosine similarity are unsupervised/vector-space methods. That is why
   it works for any role without training data.
10. **How is this different from an ATS?** An ATS filters for a company.
    SkillBridge is for the student: it explains the gap and generates a
    study plan and interview questions. Same core idea, opposite user.
11. **What if scikit-learn is not installed?** A pure-Python TF-IDF
    fallback computes the same similarity, so the app never crashes.
12. **How do you read PDF/DOCX resumes?** pypdf extracts text page by
    page; python-docx reads paragraphs. Then the same pipeline runs.
13. **How is the 14-day plan generated?** Missing skills sorted by
    weight, one focus per day with a concrete task, revision every 7th
    day, mock interview + re-check on day 14.
14. **How are interview questions chosen?** Gap skills first (questions
    you are likely to fail), then matched skills (questions to prove
    your strengths), from a curated question bank per skill.
15. **Limitations?** Taxonomy is hand-built, so a brand-new skill name
    may be missed; it checks skill presence, not depth of experience;
    synonym handling is alias-based, not embedding-based.
16. **How would you improve it with embeddings?** Replace/augment TF-IDF
    with sentence-transformer embeddings for semantic matching — "built
    ML models" would match "machine learning experience" even without
    shared words. Trade-off: heavier model, slower, less explainable.
17. **Why Streamlit?** Fast Python-only UI with charts and file upload;
    free deployment on Streamlit Cloud; the ML logic stays in a separate
    tested module.
18. **How did you test it?** 13 unit tests: alias extraction, the
    Java/JavaScript trap, TF-IDF identical=1, unrelated≈0, perfect match,
    empty resume, gap ordering, plan shape, report content.
19. **Privacy?** Everything runs locally / in the user's own session. No
    API key, no resume data sent to any third-party AI service.
20. **Future scope?** Embedding-based semantic matching, skill-depth
    scoring from project descriptions, company-wise JD library, progress
    tracking across re-checks, and Hindi/regional-language JD support.

## Tech stack

Python · scikit-learn (TF-IDF, cosine similarity) · Streamlit · pandas ·
pypdf · python-docx
