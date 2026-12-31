"""SkillBridge AI — Explainable Placement Readiness Analyzer (Streamlit)."""
import io

import streamlit as st

from skillbridge import SAMPLE_JD, SAMPLE_RESUME, analyse, build_report

st.set_page_config(page_title="SkillBridge AI", page_icon="🌉", layout="wide")

st.markdown("""
<style>
  .stApp { background: linear-gradient(160deg,#0b1220 0%,#101a30 55%,#0d1f2d 100%); }
  h1,h2,h3 { color:#e8f1ff !important; }
  p, li, label, .stMarkdown { color:#c7d5ea; }
  .hero { padding:1.4rem 1.6rem; border-radius:18px; margin-bottom:1rem;
          background:linear-gradient(120deg,rgba(45,212,191,.18),rgba(59,130,246,.18));
          border:1px solid rgba(125,211,252,.35); }
  .hero h1 { margin:0; font-size:2.2rem; }
  .hero p { margin:.35rem 0 0; font-size:1.02rem; }
  .card { padding:1rem 1.2rem; border-radius:14px; height:100%;
          background:rgba(15,23,42,.72); border:1px solid rgba(125,211,252,.25); }
  .score { font-size:3.4rem; font-weight:800; color:#2dd4bf; line-height:1; }
  .chip { display:inline-block; padding:.18rem .6rem; margin:.15rem;
          border-radius:999px; font-size:.85rem; }
  .chip-ok { background:rgba(45,212,191,.18); color:#5eead4;
             border:1px solid rgba(45,212,191,.5); }
  .chip-gap { background:rgba(251,113,133,.15); color:#fda4af;
              border:1px solid rgba(251,113,133,.5); }
  .stButton>button { background:linear-gradient(90deg,#14b8a6,#2563eb);
                     color:white; border:0; border-radius:10px;
                     padding:.55rem 1.4rem; font-weight:700; }
  textarea { background:#0f172a !important; color:#e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🌉 SkillBridge AI</h1>
  <p><b>Explainable Placement Readiness Analyzer.</b> Paste your resume and a
  job description. Get a readiness score you can explain line by line —
  matched skills, missing skills, a 14-day study plan and likely interview
  questions. ML inside: TF-IDF + cosine similarity (scikit-learn) with
  weighted skill-gap scoring. No API key, runs fully on your machine.</p>
</div>
""", unsafe_allow_html=True)


def read_upload(uploaded):
    if uploaded is None:
        return ""
    name = uploaded.name.lower()
    data = uploaded.read()
    try:
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            return "\n".join((p.extract_text() or "")
                             for p in PdfReader(io.BytesIO(data)).pages)
        if name.endswith(".docx"):
            import docx
            return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
        return data.decode("utf-8", errors="ignore")
    except Exception as exc:  # keep the demo alive, tell the user plainly
        st.warning(f"Could not read {uploaded.name} ({exc}). Paste the text instead.")
        return ""


with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. **Skill extraction** — a taxonomy of 45+ skills with aliases "
        "finds skills in both texts.\n"
        "2. **TF-IDF + cosine similarity** (scikit-learn) measures how "
        "close your resume language is to the job description.\n"
        "3. **Weighted gap scoring** — skills the JD repeats, and core "
        "AI/ML skills, carry more weight.\n"
        "4. **Explainable score** — every number shows its formula.\n"
        "5. **14-day plan + questions** generated from your gaps.")
    st.caption("Different from a normal resume checker: it does not give "
               "one magic number. It shows WHY, and what to learn next.")

if "resume" not in st.session_state:
    st.session_state.resume = ""
    st.session_state.jd = ""

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("1 · Your resume")
    uploaded = st.file_uploader("Upload resume (PDF, DOCX or TXT)",
                                type=["pdf", "docx", "txt"])
    if uploaded is not None:
        text = read_upload(uploaded)
        if text:
            st.session_state.resume = text
    st.session_state.resume = st.text_area(
        "…or paste resume text", value=st.session_state.resume, height=260)
with col_b:
    st.subheader("2 · Job description")
    role = st.text_input("Company / role name", value="AI/ML Engineer Intern")
    st.session_state.jd = st.text_area(
        "Paste the job description", value=st.session_state.jd, height=260)

btn1, btn2 = st.columns([1, 3])
with btn1:
    analyse_clicked = st.button("Analyse readiness", type="primary")
with btn2:
    if st.button("Load sample resume + JD (demo)"):
        st.session_state.resume = SAMPLE_RESUME
        st.session_state.jd = SAMPLE_JD
        st.rerun()

if analyse_clicked:
    if len(st.session_state.resume.strip()) < 80 or \
            len(st.session_state.jd.strip()) < 80:
        st.error("Please add a fuller resume and job description "
                 "(or click the sample demo button).")
    else:
        st.session_state.result = analyse(st.session_state.resume,
                                          st.session_state.jd)
        st.session_state.role = role

result = st.session_state.get("result")
if result:
    st.divider()
    left, mid, right = st.columns([1, 1.4, 1.4])
    with left:
        st.markdown(f"""<div class="card"><div>Readiness score</div>
        <div class="score">{result['readiness']}<span style="font-size:1.2rem">/100</span></div>
        <p>{result['verdict']}</p></div>""", unsafe_allow_html=True)
    with mid:
        st.markdown('<div class="card"><b>Score breakdown (explainable)</b>',
                    unsafe_allow_html=True)
        st.metric("Weighted skill match (50%)", f"{result['skill_score']}/100")
        st.metric("TF-IDF similarity (30%)",
                  f"{result['similarity']} cosine → {result['similarity_score']}/100")
        st.metric("Resume sections (20%)", f"{result['section_score']}/100")
        st.caption(result["formula"])
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="card"><b>Category scores</b>',
                    unsafe_allow_html=True)
        if result["category_scores"]:
            st.bar_chart(result["category_scores"], height=220)
        st.markdown("</div>", unsafe_allow_html=True)

    tab_gap, tab_plan, tab_q, tab_sections = st.tabs(
        ["Skill gap", "14-day study plan", "Interview questions",
         "Resume sections"])
    with tab_gap:
        st.markdown("**Matched skills — your strengths for this role**")
        st.markdown("".join(f'<span class="chip chip-ok">✓ {s}</span>'
                            for s in result["matched"]) or "None yet",
                    unsafe_allow_html=True)
        st.markdown("**Missing skills — learn in this order (highest weight first)**")
        st.markdown("".join(
            f'<span class="chip chip-gap">✗ {s} · weight {result["weights"][s]}</span>'
            for s in result["missing"]) or "None — full match 🎉",
            unsafe_allow_html=True)
        if result["extra_skills"]:
            st.caption("Extra skills in your resume (not asked here, still "
                       "useful): " + ", ".join(result["extra_skills"]))
    with tab_plan:
        for item in result["plan"]:
            st.markdown(f"**Day {item['day']} — {item['focus']}:** {item['task']}")
    with tab_q:
        for q in result["questions"]:
            st.markdown(f"- **{q['skill']}** ({q['type']}): {q['question']}")
    with tab_sections:
        st.bar_chart(result["sections"], height=260)
        weak = [s for s, v in result["sections"].items() if v < 50]
        if weak:
            st.warning("Weak resume sections to fix: " + ", ".join(weak))

    report = build_report(result, st.session_state.get("role", "Target role"))
    st.download_button("⬇ Download full report (Markdown)", report,
                       file_name="skillbridge-report.md", mime="text/markdown")
else:
    st.info("Tip for demo: click **Load sample resume + JD**, then "
            "**Analyse readiness**. The sample is a real placement-style "
            "resume and an AI/ML intern JD.")
