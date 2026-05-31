import streamlit as st
import json
import pandas as pd
from parser import extract_text
from analyzer import (
    analyze_resume_standalone,
    analyze_resume_vs_jd,
    bulk_rank_resumes,
    load_sentence_model,
    load_spacy_model,
    load_quantification_classifier,
)

# ── Eagerly load all heavy models on main thread (prevents Windows 0xC0000005 crash)
load_sentence_model()
load_spacy_model()
load_quantification_classifier()

# ─────────────────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e2e8f0;
}
section[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(12px);
    border-right: 1px solid rgba(255,255,255,0.1);
}
.result-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(8px);
}
.result-card h4 {
    color: #a78bfa;
    margin: 0 0 0.6rem 0;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.skill-badge {
    display: inline-block;
    background: linear-gradient(135deg, #7c3aed, #4f46e5);
    color: #fff;
    border-radius: 20px;
    padding: 3px 12px;
    margin: 3px;
    font-size: 0.8rem;
    font-weight: 500;
}
.skill-badge-missing {
    display: inline-block;
    background: rgba(239,68,68,0.2);
    border: 1px solid rgba(239,68,68,0.5);
    color: #fca5a5;
    border-radius: 20px;
    padding: 3px 12px;
    margin: 3px;
    font-size: 0.8rem;
    font-weight: 500;
}
.skill-badge-present {
    display: inline-block;
    background: rgba(34,197,94,0.2);
    border: 1px solid rgba(34,197,94,0.5);
    color: #86efac;
    border-radius: 20px;
    padding: 3px 12px;
    margin: 3px;
    font-size: 0.8rem;
    font-weight: 500;
}
.section-pill {
    display: inline-block;
    background: rgba(99,102,241,0.25);
    border: 1px solid rgba(99,102,241,0.5);
    color: #a5b4fc;
    border-radius: 8px;
    padding: 2px 10px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 0.4rem;
}
.score-display {
    text-align: center;
    padding: 1.5rem;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
}
.score-display .score-number {
    font-size: 3rem;
    font-weight: 700;
    line-height: 1;
}
.score-display .score-label {
    font-size: 0.8rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.3rem;
}
.score-high   { color: #4ade80; }
.score-medium { color: #facc15; }
.score-low    { color: #f87171; }
.breakdown-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.6rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.06);
}
.breakdown-label    { flex: 0 0 160px; font-size: 0.85rem; color: #cbd5e1; }
.breakdown-bar-wrap { flex: 1; background: rgba(255,255,255,0.08); border-radius: 6px; height: 8px; }
.breakdown-bar      { height: 8px; border-radius: 6px; background: linear-gradient(90deg, #7c3aed, #4f46e5); }
.breakdown-pts      { flex: 0 0 60px; text-align: right; font-size: 0.85rem; color: #a78bfa; font-weight: 600; }
.req-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.5rem 0.8rem;
    border-radius: 8px;
    margin-bottom: 0.4rem;
    background: rgba(255,255,255,0.04);
    font-size: 0.85rem;
}
.req-met   { border-left: 3px solid #4ade80; }
.req-unmet { border-left: 3px solid #f87171; }
.stTextArea textarea {
    background: rgba(0,0,0,0.3) !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    font-family: 'Courier New', monospace !important;
    font-size: 0.82rem !important;
}
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 0.8rem 1rem;
}
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.4rem !important;
    transition: opacity 0.2s ease !important;
}
.stButton > button:hover { opacity: 0.85 !important; }
hr { border-color: rgba(255,255,255,0.1) !important; }
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.04);
    border: 2px dashed rgba(124,58,237,0.5);
    border-radius: 14px;
    padding: 1rem;
}
.stAlert { border-radius: 10px !important; }
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.04);
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #94a3b8 !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helper render functions
# ─────────────────────────────────────────────────────────────────────────────

def score_color_class(score: float) -> str:
    if score >= 70:
        return "score-high"
    elif score >= 45:
        return "score-medium"
    return "score-low"


def render_score_display(score: float, label: str):
    css_class = score_color_class(score)
    st.markdown(f"""
    <div class="score-display">
        <div class="score-number {css_class}">{score}</div>
        <div class="score-label">{label}</div>
    </div>
    """, unsafe_allow_html=True)


def render_strength_breakdown(breakdown: dict):
    labels = {
        'contact':          '📇 Contact Info',
        'sections':         '📑 Sections',
        'skills':           '🛠 Skill Density',
        'quantification':   '📊 Quantification',
        'action_verbs':     '💬 Action Verbs',
        'experience_depth': '🏢 Experience Depth',
    }
    st.markdown("#### Score Breakdown")
    for key, label in labels.items():
        if key not in breakdown:
            continue
        d = breakdown[key]
        pts = d['score']
        max_pts = d['max']
        pct = int((pts / max_pts) * 100) if max_pts else 0
        tip = d.get('tip')
        st.markdown(f"""
        <div class="breakdown-row">
            <div class="breakdown-label">{label}</div>
            <div class="breakdown-bar-wrap">
                <div class="breakdown-bar" style="width:{pct}%"></div>
            </div>
            <div class="breakdown-pts">{pts}/{max_pts}</div>
        </div>
        """, unsafe_allow_html=True)
        if tip:
            st.caption(f"💡 {tip}")


def render_skill_badges(skills: list, badge_class: str = "skill-badge"):
    if skills:
        html = "".join(f'<span class="{badge_class}">{s}</span>' for s in sorted(skills))
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.caption("None found.")


def render_requirement_gaps(gaps: list):
    if not gaps:
        st.caption("No structured experience requirements detected in JD.")
        return
    for g in gaps:
        css  = "req-met" if g['meets_requirement'] else "req-unmet"
        icon = "✅" if g['meets_requirement'] else "❌"
        years_req   = g['years_required']
        years_found = g['years_found_in_resume']
        years_str   = f"{years_found} yrs found" if years_found is not None else "years not detected"
        st.markdown(f"""
        <div class="req-row {css}">
            <span>{icon} <strong>{g['skill']}</strong></span>
            <span style="color:#94a3b8">{years_req}+ yrs required &nbsp;·&nbsp; {years_str}</span>
        </div>
        """, unsafe_allow_html=True)


def render_section_scores(section_scores: dict):
    if not section_scores:
        st.caption("No sections detected for targeted scoring.")
        return
    cols = st.columns(len(section_scores))
    for i, (section, score) in enumerate(section_scores.items()):
        with cols[i]:
            st.metric(section.capitalize(), f"{score}%")


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar  (End User resume upload only)
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 Resume Analyzer")
    st.markdown("---")
    st.markdown("### End User — Upload Resume")
    uploaded_file = st.file_uploader(
        "Upload your PDF resume",
        type=["pdf"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("parser.py · analyzer.py")


# ─────────────────────────────────────────────────────────────────────────────
# Page header + tabs
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("# 📄 Resume Analyzer")
tab_user, tab_bulk = st.tabs(["👤 End User", "🏢 Hiring Company — Bulk Ranker"])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — END USER
# NOTE: No st.stop() anywhere in this block. All branching uses if/else so
#       Streamlit continues rendering tab_bulk regardless of this tab's state.
# ═════════════════════════════════════════════════════════════════════════════
with tab_user:

    if not uploaded_file:
        st.info("👈  Upload your resume PDF from the sidebar to get started.")

    else:
        with st.spinner("Parsing PDF…"):
            raw_text = extract_text(uploaded_file)

        if raw_text is None:
            st.error(
                "⚠️ Could not extract text from this PDF. "
                "It may be scanned/image-based. OCR is not yet implemented."
            )

        else:
            st.markdown("### 🎯 Job Description *(optional)*")
            jd_text = st.text_area(
                "Paste a job description to compare your resume against it. "
                "Leave blank for a standalone strength analysis.",
                height=140,
                placeholder="e.g. We are looking for a Python developer with 3+ years of experience in ML…",
                label_visibility="collapsed",
                key="user_jd",
            )

            analyze_btn = st.button("🔍 Analyze Resume", use_container_width=False)
            st.markdown("---")

            if not analyze_btn:
                st.caption("Press **Analyze Resume** to run the full analysis.")

            else:
                # ── Run analysis (extraction happens once via standalone)
                with st.spinner("Running analysis…"):
                    standalone = analyze_resume_standalone(raw_text)
                    if jd_text.strip():
                        result = analyze_resume_vs_jd(
                            raw_text, jd_text.strip(), standalone_result=standalone
                        )
                    else:
                        result = standalone

                # ── A: Resume Strength
                st.markdown("## 🏆 Resume Strength")
                strength = result['strength']

                col_score, col_breakdown = st.columns([1, 3])
                with col_score:
                    render_score_display(strength['total'], "Overall Strength")
                with col_breakdown:
                    render_strength_breakdown(strength['breakdown'])

                tips = [
                    d.get('tip') for d in strength['breakdown'].values()
                    if isinstance(d, dict) and d.get('tip')
                ]
                if tips:
                    st.markdown("#### 💡 Improvement Suggestions")
                    for tip in tips:
                        st.markdown(f"- {tip}")

                st.markdown("---")

                # ── B: Contact & Skills
                col_contact, col_skills = st.columns(2)

                with col_contact:
                    st.markdown("### 📇 Contact Info")
                    contact = result['contact']
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown(
                            f'<div class="result-card"><h4>Email</h4>'
                            f'<p>{contact["email"] or "—"}</p></div>',
                            unsafe_allow_html=True,
                        )
                    with c2:
                        st.markdown(
                            f'<div class="result-card"><h4>Phone</h4>'
                            f'<p>{contact["phone"] or "—"}</p></div>',
                            unsafe_allow_html=True,
                        )
                    with c3:
                        st.markdown(
                            f'<div class="result-card"><h4>LinkedIn</h4>'
                            f'<p>{contact["linkedin"] or "—"}</p></div>',
                            unsafe_allow_html=True,
                        )

                with col_skills:
                    st.markdown("### 🛠 Skills Detected")
                    render_skill_badges(result['skills'])
                    st.caption(f"{len(result['skills'])} skill(s) matched from skills database.")

                st.markdown("---")

                # ── C: Entities & Sections
                col_ent, col_sec = st.columns(2)

                with col_ent:
                    st.markdown("### 🏢 Organizations & Dates")
                    entities = result['entities']
                    if entities['organizations']:
                        st.markdown("**Organizations**")
                        for org in entities['organizations']:
                            st.markdown(f"- {org}")
                    else:
                        st.caption("No organizations detected.")
                    if entities['dates']:
                        st.markdown("**Dates**")
                        for d in entities['dates']:
                            st.markdown(f"- {d}")

                with col_sec:
                    st.markdown("### 📑 Sections Found")
                    sections = result['sections']
                    found = [s for s in sections if s != 'full_text']
                    if found:
                        for s in found:
                            st.markdown(
                                f'<span class="section-pill">{s}</span>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.warning("No standard section headers detected.")

                # ── D: JD Comparison (only rendered when a JD was provided)
                if jd_text.strip() and 'overall_score' in result:
                    st.markdown("---")
                    st.markdown("## 🎯 Job Description Match")

                    s1, s2, s3 = st.columns(3)
                    with s1:
                        render_score_display(result['overall_score'], "Overall Match")
                    with s2:
                        render_score_display(result['semantic_score'], "Semantic Score")
                    with s3:
                        render_score_display(result['keyword_match'], "Skill Match")

                    st.markdown("---")
                    st.markdown("#### 📐 Section-Level Similarity vs JD")
                    st.caption("How closely each resume section aligns with the job description.")
                    render_section_scores(result.get('section_scores', {}))

                    st.markdown("---")
                    col_present, col_missing = st.columns(2)
                    with col_present:
                        st.markdown("#### ✅ JD Skills You Have")
                        render_skill_badges(result.get('present_skills', []), "skill-badge-present")
                    with col_missing:
                        st.markdown("#### ❌ JD Skills You're Missing")
                        render_skill_badges(result.get('missing_skills', []), "skill-badge-missing")

                    st.markdown("---")
                    st.markdown("#### 📋 Experience Requirement Check")
                    st.caption(
                        "Checks explicit year-of-experience requirements from the JD. "
                        "Year detection is heuristic — verify manually if something looks off."
                    )
                    render_requirement_gaps(result.get('requirement_gaps', []))

                    degrees = result.get('jd_requirements', {}).get('degree_requirements', [])
                    if degrees:
                        st.markdown("#### 🎓 Degree Requirements in JD")
                        for d in degrees:
                            field_str = f" in {d['field']}" if d.get('field') else ""
                            st.markdown(f"- **{d['level'].capitalize()}**{field_str}")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — BULK RANKER
# NOTE: No st.stop() here either. All branching uses if/elif/else.
# ═════════════════════════════════════════════════════════════════════════════
with tab_bulk:

    st.markdown("### 🏢 Bulk Resume Ranker")
    st.markdown(
        "Upload multiple resumes and a job description. "
        "The analyzer scores and ranks every candidate — no manual reading required."
    )
    st.markdown("---")

    st.markdown("#### 📋 Job Description *(required)*")
    bulk_jd = st.text_area(
        "Paste the job description here.",
        height=160,
        placeholder="e.g. We are looking for a backend engineer with 3+ years of Python and experience in AWS…",
        label_visibility="collapsed",
        key="bulk_jd",
    )

    st.markdown("#### 📂 Upload Resumes")
    bulk_files = st.file_uploader(
        "Upload one or more PDF resumes",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="bulk_upload",
    )

    run_bulk = st.button("🚀 Rank All Resumes", use_container_width=False)
    st.markdown("---")

    if not run_bulk:
        st.caption("Upload resumes and a JD, then press **Rank All Resumes**.")

    elif not bulk_jd.strip():
        st.error("Please paste a job description before ranking.")

    elif not bulk_files:
        st.error("Please upload at least one resume PDF.")

    else:
        # ── Parse all PDFs
        resume_list  = []
        parse_errors = []

        progress = st.progress(0, text="Parsing PDFs…")
        for i, f in enumerate(bulk_files):
            text = extract_text(f)
            if text:
                resume_list.append({'filename': f.name, 'text': text})
            else:
                parse_errors.append(f.name)
            progress.progress(
                (i + 1) / len(bulk_files),
                text=f"Parsed {i + 1}/{len(bulk_files)}",
            )
        progress.empty()

        if parse_errors:
            st.warning(f"Could not extract text from: {', '.join(parse_errors)}. These were skipped.")

        if not resume_list:
            st.error("No readable resumes found. All uploads failed text extraction.")

        else:
            with st.spinner(f"Analyzing {len(resume_list)} resume(s)… this may take a moment."):
                ranked = bulk_rank_resumes(resume_list, bulk_jd.strip())

            # ── Summary table
            st.markdown(f"## 🏆 Results — {len(ranked)} Candidates Ranked")

            table_rows = []
            for rank, r in enumerate(ranked, start=1):
                if 'error' in r:
                    table_rows.append({
                        'Rank': rank,
                        'File': r['filename'],
                        'Overall %': '—',
                        'Semantic %': '—',
                        'Skill Match %': '—',
                        'Strength /100': '—',
                        'Skills Found': '—',
                        'Missing Skills': '—',
                    })
                else:
                    table_rows.append({
                        'Rank': rank,
                        'File': r['filename'],
                        'Overall %': r.get('overall_score', 0),
                        'Semantic %': r.get('semantic_score', 0),
                        'Skill Match %': r.get('keyword_match', 0),
                        'Strength /100': r.get('strength', {}).get('total', 0),
                        'Skills Found': len(r.get('present_skills', [])),
                        'Missing Skills': len(r.get('missing_skills', [])),
                    })

            df = pd.DataFrame(table_rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "⬇️ Download Rankings as CSV",
                data=csv_data,
                file_name="ranked_candidates.csv",
                mime="text/csv",
            )

            st.markdown("---")

            # ── Per-candidate detail expanders
            st.markdown("## 🔍 Per-Candidate Details")
            for rank, r in enumerate(ranked, start=1):
                if 'error' in r:
                    with st.expander(f"#{rank} — {r['filename']} ⚠️ Parse Error"):
                        st.error(f"Error: {r['error']}")
                    continue

                label = (
                    f"#{rank} — {r['filename']}  |  "
                    f"Overall: {r['overall_score']}%  ·  "
                    f"Strength: {r['strength']['total']}/100"
                )
                with st.expander(label):
                    d1, d2, d3, d4 = st.columns(4)
                    d1.metric("Overall Match",   f"{r['overall_score']}%")
                    d2.metric("Semantic Score",  f"{r['semantic_score']}%")
                    d3.metric("Skill Match",     f"{r['keyword_match']}%")
                    d4.metric("Resume Strength", f"{r['strength']['total']}/100")

                    st.markdown("---")
                    col_p, col_m = st.columns(2)
                    with col_p:
                        st.markdown("**✅ JD Skills Present**")
                        render_skill_badges(r.get('present_skills', []), "skill-badge-present")
                    with col_m:
                        st.markdown("**❌ JD Skills Missing**")
                        render_skill_badges(r.get('missing_skills', []), "skill-badge-missing")

                    st.markdown("---")
                    st.markdown("**📋 Experience Requirements**")
                    render_requirement_gaps(r.get('requirement_gaps', []))

                    st.markdown("---")
                    render_strength_breakdown(r['strength']['breakdown'])

                    contact = r.get('contact', {})
                    st.markdown("---")
                    st.markdown("**📇 Contact**")
                    st.caption(
                        f"Email: {contact.get('email') or '—'}  ·  "
                        f"Phone: {contact.get('phone') or '—'}  ·  "
                        f"LinkedIn: {contact.get('linkedin') or '—'}"
                    )