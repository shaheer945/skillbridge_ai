"""SkillBridge AI core logic.

Explainable Placement Readiness Analyzer.
ML: TF-IDF vectorisation + cosine similarity (scikit-learn),
skill-taxonomy extraction, weighted skill-gap scoring.
No API key. Everything runs locally.
"""
import math
import re
from collections import Counter

# ---------------------------------------------------------------- taxonomy
# skill -> (category, [aliases])   aliases are matched case-insensitively
TAXONOMY = {
    # Programming
    "Python": ("Programming", ["python"]),
    "Java": ("Programming", ["java"]),
    "C++": ("Programming", ["c++", "cpp"]),
    "JavaScript": ("Programming", ["javascript", "js"]),
    "TypeScript": ("Programming", ["typescript"]),
    "SQL": ("Programming", ["sql", "mysql", "postgresql", "postgres"]),
    "Data Structures": ("Programming", ["data structures", "dsa", "algorithms"]),
    "OOP": ("Programming", ["oop", "object oriented", "object-oriented"]),
    "Git": ("Tools", ["git", "github", "gitlab"]),
    "Linux": ("Tools", ["linux", "unix", "bash", "shell scripting"]),
    "REST API": ("Web", ["rest api", "restful", "rest apis", "api development"]),
    "HTML/CSS": ("Web", ["html", "css"]),
    "React": ("Web", ["react", "reactjs", "react.js"]),
    "Node.js": ("Web", ["node.js", "nodejs", "node js"]),
    "Flask": ("Web", ["flask"]),
    "Django": ("Web", ["django"]),
    "Streamlit": ("Web", ["streamlit"]),
    # ML / AI
    "Machine Learning": ("AI/ML", ["machine learning", "ml models", "ml model"]),
    "Deep Learning": ("AI/ML", ["deep learning", "neural network", "neural networks"]),
    "NLP": ("AI/ML", ["nlp", "natural language processing", "text classification"]),
    "Computer Vision": ("AI/ML", ["computer vision", "image classification", "opencv", "object detection"]),
    "Scikit-learn": ("AI/ML", ["scikit-learn", "sklearn"]),
    "TensorFlow": ("AI/ML", ["tensorflow"]),
    "PyTorch": ("AI/ML", ["pytorch"]),
    "Pandas": ("Data", ["pandas"]),
    "NumPy": ("Data", ["numpy"]),
    "Data Analysis": ("Data", ["data analysis", "data analytics", "eda", "exploratory data"]),
    "Data Visualisation": ("Data", ["data visualisation", "data visualization", "matplotlib", "seaborn", "tableau", "power bi"]),
    "Statistics": ("Data", ["statistics", "statistical", "probability", "hypothesis testing"]),
    "Excel": ("Data", ["excel", "spreadsheets"]),
    "Generative AI / LLMs": ("AI/ML", ["generative ai", "llm", "llms", "large language model", "prompt engineering", "rag", "chatgpt", "groq", "openai"]),
    "Model Deployment": ("AI/ML", ["model deployment", "deploying models", "mlops", "model serving", "deployed", "deployment"]),
    # Cloud / DevOps
    "AWS": ("Cloud/DevOps", ["aws", "amazon web services", "ec2", "s3"]),
    "Azure": ("Cloud/DevOps", ["azure"]),
    "GCP": ("Cloud/DevOps", ["gcp", "google cloud"]),
    "Docker": ("Cloud/DevOps", ["docker", "containers", "containerisation", "containerization"]),
    "Kubernetes": ("Cloud/DevOps", ["kubernetes", "k8s"]),
    "CI/CD": ("Cloud/DevOps", ["ci/cd", "continuous integration", "continuous deployment", "jenkins", "github actions"]),
    "Render/Heroku Deployment": ("Cloud/DevOps", ["render", "heroku", "vercel", "netlify", "streamlit cloud"]),
    # Core CS
    "DBMS": ("Core CS", ["dbms", "database management", "databases", "database design"]),
    "Operating Systems": ("Core CS", ["operating systems", "operating system", "os concepts"]),
    "Computer Networks": ("Core CS", ["computer networks", "networking", "tcp/ip"]),
    "System Design": ("Core CS", ["system design", "scalable systems", "distributed systems"]),
    "Testing": ("Tools", ["unit testing", "testing", "pytest", "test cases", "selenium"]),
    "Agile": ("Tools", ["agile", "scrum", "jira", "sprint"]),
    # Soft
    "Communication": ("Soft Skills", ["communication", "presentation", "presenting"]),
    "Teamwork": ("Soft Skills", ["teamwork", "team player", "collaboration", "collaborated"]),
    "Problem Solving": ("Soft Skills", ["problem solving", "problem-solving", "analytical thinking"]),
    "Leadership": ("Soft Skills", ["leadership", "led a team", "mentoring", "mentored"]),
}

CATEGORY_WEIGHT = {
    "Programming": 1.2, "AI/ML": 1.3, "Data": 1.15, "Web": 1.0,
    "Cloud/DevOps": 1.1, "Core CS": 1.1, "Tools": 0.9, "Soft Skills": 0.7,
}

QUESTIONS = {
    "Python": ["What is the difference between a list and a tuple in Python?",
               "How does Python handle memory management and garbage collection?"],
    "SQL": ["Write a query to find the second-highest salary from an Employee table.",
            "What is the difference between INNER JOIN and LEFT JOIN? Give an example."],
    "Machine Learning": ["Explain bias vs variance with a simple example.",
                         "How do you handle an imbalanced dataset?",
                         "Difference between supervised and unsupervised learning?"],
    "Deep Learning": ["What is backpropagation and why do we need activation functions?",
                      "How do you prevent overfitting in a neural network?"],
    "NLP": ["What is TF-IDF and how is it different from bag-of-words?",
            "Explain tokenisation, stop-words and stemming."],
    "Computer Vision": ["How does a CNN detect edges and shapes in an image?",
                        "What data augmentation techniques have you used and why?"],
    "Scikit-learn": ["What is a Pipeline in scikit-learn and why is it useful?",
                     "How do you choose between Random Forest and Logistic Regression?"],
    "TensorFlow": ["Difference between TensorFlow and PyTorch — when would you pick each?"],
    "PyTorch": ["What is autograd in PyTorch? Explain tensors vs NumPy arrays."],
    "Pandas": ["How do you handle missing values in a DataFrame? groupby vs pivot?"],
    "Statistics": ["What is a p-value? Explain Type I and Type II errors."],
    "Data Analysis": ["Walk me through how you clean a messy dataset step by step."],
    "Generative AI / LLMs": ["What is RAG and how does it reduce hallucination?",
                             "How do you evaluate an LLM application's output quality?"],
    "Model Deployment": ["How did you deploy your model? What breaks first in production?",
                         "What is model drift and how do you monitor it?"],
    "AWS": ["Difference between EC2, Lambda and S3 — one use case each."],
    "Docker": ["What is the difference between a Docker image and a container?",
               "Write the main lines of a Dockerfile for a Python app."],
    "Kubernetes": ["What problem does Kubernetes solve that Docker alone cannot?"],
    "CI/CD": ["Explain your CI/CD pipeline. What runs on every push?"],
    "REST API": ["What makes an API RESTful? Difference between PUT and PATCH?"],
    "React": ["What is the virtual DOM? Explain useState and useEffect."],
    "Data Structures": ["When would you use a hash map over a binary search tree?",
                        "Explain time complexity of quicksort in best and worst case."],
    "DBMS": ["What is normalisation? Explain 1NF, 2NF, 3NF with an example.",
             "What is an index and when does it hurt performance?"],
    "Operating Systems": ["Difference between a process and a thread?",
                          "What is deadlock? Name the four necessary conditions."],
    "Computer Networks": ["Explain what happens when you type a URL in the browser.",
                          "TCP vs UDP — when is UDP the right choice?"],
    "System Design": ["Design a URL shortener. Where is the bottleneck at 1M users?"],
    "Git": ["Difference between git merge and git rebase? How do you fix a bad commit?"],
    "Java": ["Difference between JDK, JRE and JVM? Why is Java platform independent?"],
    "JavaScript": ["Explain closures and the event loop in JavaScript."],
    "Communication": ["Tell me about a time you explained a technical idea to a non-technical person."],
    "Teamwork": ["Tell me about a conflict in your team project. How did you solve it?"],
    "Problem Solving": ["Describe the hardest bug you fixed. How did you find the root cause?"],
}

STUDY_TASKS = {
    "Docker": "Install Docker, containerise one of your projects, push the image to Docker Hub",
    "Kubernetes": "Learn pods/services/deployments; deploy a hello-world app on minikube",
    "AWS": "Create a free-tier account; deploy a static site on S3 and an app on EC2",
    "SQL": "Practice 15 queries: joins, group by, subqueries, window functions (LeetCode SQL 50)",
    "Statistics": "Revise mean/median, distributions, p-value, A/B testing with 2 practice problems",
    "System Design": "Study URL shortener + rate limiter; draw the architecture on paper",
    "TensorFlow": "Build one image classifier with Keras; compare the same model in PyTorch",
    "PyTorch": "Rebuild one small model in PyTorch; understand tensors and autograd",
    "Deep Learning": "Revise perceptron, backprop, CNN, RNN; train one CNN on CIFAR-10",
    "CI/CD": "Add a GitHub Actions workflow that runs your tests on every push",
    "Testing": "Write pytest unit tests for one project; aim for the core logic covered",
    "React": "Build a small CRUD app with hooks; deploy it on Vercel",
    "Data Structures": "Solve 10 problems: arrays, hash maps, trees, graphs (timed, 30 min each)",
    "DBMS": "Revise normalisation, indexing, transactions (ACID) with examples",
    "Operating Systems": "Revise process/thread, scheduling, deadlock, paging with diagrams",
    "Computer Networks": "Revise OSI layers, TCP vs UDP, DNS, HTTP vs HTTPS",
}


def _alias_pattern(alias):
    return r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"


def extract_skills(text):
    """Return {skill: count} found in text via the taxonomy."""
    low = (text or "").lower()
    found = {}
    for skill, (_cat, aliases) in TAXONOMY.items():
        # max over aliases, so "pytest + unit testing" is one skill mention,
        # not double weight for the same skill
        count = max((len(re.findall(_alias_pattern(a), low)) for a in aliases),
                    default=0)
        if count:
            found[skill] = count
    return found


def tfidf_cosine(text_a, text_b):
    """TF-IDF + cosine similarity with scikit-learn. Returns 0..1.

    Falls back to a small pure-Python TF-IDF if scikit-learn is missing,
    so the app never crashes on a fresh machine.
    """
    a, b = (text_a or "").strip(), (text_b or "").strip()
    if not a or not b:
        return 0.0
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                              sublinear_tf=True)
        matrix = vec.fit_transform([a, b])
        return float(cosine_similarity(matrix[0], matrix[1])[0][0])
    except Exception:
        return _tfidf_cosine_fallback(a, b)


def _tokens(text):
    stop = set("the and for with you your are will have has this that from "
               "our who can all any per via etc".split())
    return [t for t in re.findall(r"[a-z][a-z0-9+#.]*", text.lower())
            if t not in stop and len(t) > 1]


def _tfidf_cosine_fallback(a, b):
    docs = [_tokens(a), _tokens(b)]
    vocab = sorted(set(docs[0]) | set(docs[1]))
    if not vocab:
        return 0.0
    vectors = []
    for doc in docs:
        tf = Counter(doc)
        vec = []
        for term in vocab:
            df = sum(1 for d in docs if term in d)
            idf = math.log((1 + len(docs)) / (1 + df)) + 1
            vec.append((1 + math.log(tf[term])) * idf if tf[term] else 0.0)
        vectors.append(vec)
    dot = sum(x * y for x, y in zip(*vectors))
    norm = math.sqrt(sum(x * x for x in vectors[0])) * \
        math.sqrt(sum(y * y for y in vectors[1]))
    return dot / norm if norm else 0.0


SECTION_CHECKS = {
    "Contact / links": [r"@", r"github\.com", r"linkedin\.com", r"\b\d{10}\b"],
    "Skills section": [r"\bskills?\b", r"technical skills", r"tech stack"],
    "Projects": [r"\bprojects?\b", r"built", r"developed", r"deployed"],
    "Education": [r"b\.?tech", r"bachelor", r"university", r"college", r"cgpa|gpa|%"],
    "Experience / internship": [r"intern", r"experience", r"worked", r"training"],
    "Achievements / certs": [r"certif", r"award", r"hackathon", r"achievement", r"coursera"],
    "Quantified impact": [r"\d+\s*%", r"\d+\s*(users|students|records|requests)",
                          r"accuracy of \d", r"reduced|improved|increased"],
}


def section_scores(resume_text):
    """0..100 per resume section, based on evidence patterns."""
    low = (resume_text or "").lower()
    scores = {}
    for section, patterns in SECTION_CHECKS.items():
        hits = sum(1 for p in patterns if re.search(p, low))
        # One solid evidence pattern = section present (60); more evidence -> 100
        scores[section] = 0 if hits == 0 else min(100, 40 + 30 * hits)
    return scores


def _jd_weights(jd_skills):
    """Weight each JD skill: category weight x mention frequency (capped)."""
    weights = {}
    for skill, count in jd_skills.items():
        cat = TAXONOMY[skill][0]
        weights[skill] = CATEGORY_WEIGHT.get(cat, 1.0) * (1 + 0.25 * min(count - 1, 4))
    return weights


def analyse(resume_text, jd_text):
    """Full explainable analysis. Returns a dict the UI/report render."""
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)
    weights = _jd_weights(jd_skills)

    matched = {s: weights[s] for s in jd_skills if s in resume_skills}
    missing = {s: weights[s] for s in jd_skills if s not in resume_skills}
    total_w = sum(weights.values()) or 1.0
    skill_score = 100 * sum(matched.values()) / total_w

    similarity = tfidf_cosine(resume_text, jd_text)
    # Resume-vs-JD cosine is naturally low (different length/style);
    # 0.35 is an excellent real-world match, so scale against that.
    similarity_score = min(100.0, similarity / 0.35 * 100)

    sections = section_scores(resume_text)
    section_score = sum(sections.values()) / len(sections) if sections else 0

    readiness = round(0.50 * skill_score + 0.30 * similarity_score
                      + 0.20 * section_score)
    readiness = max(0, min(100, readiness))

    if readiness >= 80:
        verdict = "Placement ready — apply now, polish interview answers"
    elif readiness >= 65:
        verdict = "Strong match — close the top gaps and apply"
    elif readiness >= 50:
        verdict = "Good base — 2 focused weeks can make you ready"
    elif readiness >= 35:
        verdict = "Building stage — follow the 14-day plan, then re-check"
    else:
        verdict = "Early stage — start with the highest-weight missing skills"

    # Category breakdown for the chart
    categories = {}
    for skill, w in weights.items():
        cat = TAXONOMY[skill][0]
        bucket = categories.setdefault(cat, {"matched_w": 0.0, "total_w": 0.0})
        bucket["total_w"] += w
        if skill in matched:
            bucket["matched_w"] += w
    category_scores = {
        cat: round(100 * b["matched_w"] / b["total_w"]) if b["total_w"] else 0
        for cat, b in sorted(categories.items())
    }

    missing_sorted = sorted(missing, key=lambda s: -missing[s])
    matched_sorted = sorted(matched, key=lambda s: -matched[s])

    return {
        "readiness": readiness,
        "verdict": verdict,
        "skill_score": round(skill_score, 1),
        "similarity": round(similarity, 3),
        "similarity_score": round(similarity_score, 1),
        "section_score": round(section_score, 1),
        "sections": sections,
        "category_scores": category_scores,
        "matched": matched_sorted,
        "missing": missing_sorted,
        "weights": {s: round(w, 2) for s, w in weights.items()},
        "resume_skills": sorted(resume_skills),
        "jd_skills": sorted(jd_skills),
        "extra_skills": sorted(set(resume_skills) - set(jd_skills)),
        "plan": study_plan(missing_sorted, matched_sorted),
        "questions": interview_questions(missing_sorted, matched_sorted),
        "formula": ("Readiness = 50% x weighted skill match "
                    f"({skill_score:.1f}) + 30% x TF-IDF similarity score "
                    f"({similarity_score:.1f}) + 20% x resume sections "
                    f"({section_score:.1f}) = {readiness}/100"),
    }


def study_plan(missing, matched, days=14):
    """14-day plan generated from the gaps, highest weight first."""
    plan = []
    focus = list(missing) or list(matched)
    for day in range(1, days + 1):
        if day == days:
            plan.append({"day": day, "focus": "Mock interview + re-check",
                         "task": "Give one full mock interview, re-run SkillBridge "
                                 "with your updated resume, note the new score"})
            continue
        if day % 7 == 0:
            plan.append({"day": day, "focus": "Revision + project polish",
                         "task": "Revise this week's skills, update resume bullets "
                                 "with what you built, push code to GitHub"})
            continue
        skill = focus[(day - 1) % len(focus)] if focus else "Core revision"
        task = STUDY_TASKS.get(
            skill,
            f"Learn {skill} basics from one good source, build a mini example, "
            f"write 5 lines in your own words for the interview")
        plan.append({"day": day, "focus": skill, "task": task})
    return plan


def interview_questions(missing, matched):
    """Likely questions: missing skills first (gap questions), then strengths."""
    out = []
    for skill in list(missing)[:6] + list(matched)[:4]:
        qs = QUESTIONS.get(skill) or [
            f"Explain {skill} in simple words. Where have you used it?",
            f"What is one common mistake beginners make with {skill}?",
        ]
        for q in qs[:2]:
            out.append({"skill": skill,
                        "type": "Gap — prepare this" if skill in missing else "Strength — be ready to prove it",
                        "question": q})
    return out


def build_report(result, role="Target role"):
    lines = [
        f"# SkillBridge AI — Placement Readiness Report",
        f"\n**Role:** {role}  ",
        f"**Readiness score:** {result['readiness']}/100 — {result['verdict']}",
        f"\n**How the score is calculated (explainable):**\n{result['formula']}",
        f"\n- Weighted skill match: {result['skill_score']}/100",
        f"- TF-IDF cosine similarity (resume vs job description): "
        f"{result['similarity']} → scaled {result['similarity_score']}/100",
        f"- Resume section completeness: {result['section_score']}/100",
        "\n## Matched skills (your strengths for this role)",
        ", ".join(result["matched"]) or "None yet",
        "\n## Missing skills (learn in this order)",
        ", ".join(result["missing"]) or "None — full match",
        "\n## Category scores",
    ]
    lines += [f"- {c}: {s}/100" for c, s in result["category_scores"].items()]
    lines += ["\n## Resume section scores"]
    lines += [f"- {s}: {v}/100" for s, v in result["sections"].items()]
    lines += ["\n## Your 14-day study plan"]
    lines += [f"- **Day {p['day']} — {p['focus']}:** {p['task']}"
              for p in result["plan"]]
    lines += ["\n## Likely interview questions"]
    lines += [f"- ({q['skill']}) {q['question']}" for q in result["questions"]]
    lines += ["\n---\nGenerated by SkillBridge AI — TF-IDF + cosine similarity "
              "(scikit-learn), skill-taxonomy extraction, weighted gap scoring. "
              "No API key; runs fully locally."]
    return "\n".join(lines)


SAMPLE_RESUME = """Shaheer Sadique
Email: shaheersadique24@gmail.com | GitHub: github.com/shaheer945
BTech (Hons.) CSE, Lovely Professional University, Punjab (2024-2028)

SKILLS
Python, Java, SQL, Machine Learning, Scikit-learn, Pandas, NumPy, NLP,
Streamlit, Flask, React, JavaScript, HTML, CSS, Git, GitHub, REST API,
Data Structures, DBMS, OOP, Linux

PROJECTS
AI Mock Interview Coach - Built and deployed a web app that asks interview
questions and scores answers using NLP and machine learning. Deployed on
Render. Improved answer feedback time by 40%.
AI Legal Document Simplifier - NLP app that simplifies legal text using
text classification and summarisation, deployed with Flask and REST API.
AI Traffic and Accident Management System - Computer vision with OpenCV
for accident detection, Streamlit dashboard, data visualisation with
matplotlib. Accuracy of 92% on the test set.
FRIDAY Voice Assistant - Python voice assistant with speech recognition,
automation and a control-room dashboard.

EDUCATION
Class 12 Science 74.2%, Class 10 CBSE 81.2%.

CERTIFICATIONS
Coursera Machine Learning, Infosys C++ training, communication and
teamwork through college hackathon projects. Problem solving practice
on coding platforms.
"""

SAMPLE_JD = """AI/ML Engineer Intern - Placement Drive

We are looking for an AI/ML intern with strong Python and machine
learning fundamentals. You will build, evaluate and deploy ML models.

Required skills:
- Python, SQL and data structures
- Machine learning with scikit-learn, pandas and numpy
- Statistics and data analysis
- REST API development with Flask
- Git and GitHub workflow
- Model deployment experience
- Strong communication and problem solving

Preferred skills:
- Deep learning with PyTorch or TensorFlow
- NLP or computer vision project experience
- Docker and CI/CD basics
- AWS cloud exposure
- Unit testing with pytest
- Agile teamwork

You will work with senior engineers, present results, and ship models
to production. Final-year or pre-final-year BTech students may apply.
"""
