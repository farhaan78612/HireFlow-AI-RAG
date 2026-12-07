import os
import sys
import json
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional

import streamlit as st
import pandas as pd

# Ensure workspace root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import settings
from src.schemas import (
    PriorityWeights, JobDescriptionSchema, CandidateMatchResult,
    CandidateMetadata, OnlineEvalResult, OfflineEvalResult, EvalBenchmarkReport
)
from src.parser import extract_text_from_pdf, parse_resume_text, CandidateRegistry
from src.vector_store import ResumeVectorStore
from src.gemini_client import GeminiClient
from src.matcher import HireFlowMatcher
from src.evaluator import HireFlowEvaluator
from src.seed_data import seed_all, SAMPLE_JDS


# --- Page Configuration ---
st.set_page_config(
    page_title="HireFlow AI — Intelligent Candidate Search & Evaluation",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Professional Custom CSS ---
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .candidate-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        transition: transform 0.15s ease-in-out;
    }
    .candidate-card:hover {
        border-color: #3B82F6;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.1);
    }
    .badge-strong {
        background-color: #DCFCE7;
        color: #166534;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.85rem;
    }
    .badge-potential {
        background-color: #DBEAFE;
        color: #1E40AF;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.85rem;
    }
    .badge-borderline {
        background-color: #FEF3C7;
        color: #92400E;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.85rem;
    }
    .badge-notfit {
        background-color: #FEE2E2;
        color: #991B1B;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.85rem;
    }
    .chip {
        display: inline-block;
        background: #F3F4F6;
        color: #374151;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 4px;
        margin-bottom: 4px;
    }
    .chip-match {
        display: inline-block;
        background: #DCFCE7;
        color: #14532D;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 4px;
        margin-bottom: 4px;
        font-weight: 500;
    }
    .chip-missing {
        display: inline-block;
        background: #FEE2E2;
        color: #7F1D1D;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        margin-right: 4px;
        margin-bottom: 4px;
    }
    .disclaimer-box {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        font-size: 0.82rem;
        color: #1E40AF;
        margin-top: 15px;
        margin-bottom: 15px;
    }
    .badge-telemetry {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
        margin-top: 4px;
    }
    .badge-telemetry-high {
        background-color: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
    }
    .badge-telemetry-good {
        background-color: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
    }
    .badge-telemetry-warn {
        background-color: #FFFBEB;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
</style>
""", unsafe_allow_html=True)


# --- Helper Initialization Functions ---
@st.cache_resource
def get_vector_store() -> ResumeVectorStore:
    return ResumeVectorStore()

@st.cache_resource
def get_registry() -> CandidateRegistry:
    return CandidateRegistry()

@st.cache_resource
def get_gemini_client() -> GeminiClient:
    return GeminiClient()

@st.cache_resource
def get_matcher() -> HireFlowMatcher:
    return HireFlowMatcher(
        vector_store=get_vector_store(),
        registry=get_registry(),
        gemini_client=get_gemini_client()
    )

@st.cache_resource
def get_evaluator() -> HireFlowEvaluator:
    return HireFlowEvaluator(
        gemini_client=get_gemini_client(),
        matcher=get_matcher()
    )


def load_sample_jds() -> Dict[str, JobDescriptionSchema]:
    """Load pre-saved sample job descriptions."""
    sample_dir = Path(settings.SAMPLE_JDS_DIR)
    jds: Dict[str, JobDescriptionSchema] = {}
    if sample_dir.exists():
        for f in sample_dir.glob("*.json"):
            try:
                with open(f, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                    schema_obj = JobDescriptionSchema(**data)
                    jds[schema_obj.title] = schema_obj
            except Exception:
                pass

    if not jds:
        for jd_dict in SAMPLE_JDS:
            schema_obj = JobDescriptionSchema(**jd_dict)
            jds[schema_obj.title] = schema_obj

    return jds


# Initialize App Services
vector_store = get_vector_store()
registry = get_registry()
gemini_client = get_gemini_client()
matcher = get_matcher()
evaluator = get_evaluator()
sample_jds_map = load_sample_jds()

# Initialize Session State
if "search_results" not in st.session_state:
    st.session_state.search_results = []
if "selected_candidate_id" not in st.session_state:
    st.session_state.selected_candidate_id = None
if "current_jd_text" not in st.session_state:
    st.session_state.current_jd_text = ""
if "current_jd_title" not in st.session_state:
    st.session_state.current_jd_title = ""
if "online_telemetry_cache" not in st.session_state:
    st.session_state.online_telemetry_cache = {}
if "benchmark_report" not in st.session_state:
    st.session_state.benchmark_report = None


# --- Sidebar Navigation & Controls ---
with st.sidebar:
    st.markdown("### 🎯 HireFlow AI")
    st.caption("Intelligent RAG Candidate Search & Evaluation")
    st.markdown("---")

    # System Status & Health
    st.markdown("#### 📊 System Metrics")
    total_vectors = vector_store.count()
    total_registry = len(registry.df)
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.metric(label="Vectors Indexed", value=total_vectors)
    with col_s2:
        st.metric(label="Candidate Profiles", value=total_registry)

    st.markdown("---")

    # API Configuration
    st.markdown("#### 🔑 Gemini AI Status")
    api_key_env = os.getenv("GEMINI_API_KEY") or settings.GEMINI_API_KEY
    has_env_key = bool(api_key_env and not api_key_env.startswith("your_"))

    if gemini_client.is_configured:
        st.markdown(
            '<div style="background-color: #ECFDF5; border: 1px solid #A7F3D0; border-radius: 8px; padding: 8px 12px; color: #065F46; font-size: 0.85rem; font-weight: 500; margin-bottom: 8px;">'
            '🔒 <b>Gemini API:</b> Connected & Securely Loaded'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div style="background-color: #FFFBEB; border: 1px solid #FDE68A; border-radius: 8px; padding: 8px 12px; color: #92400E; font-size: 0.85rem; font-weight: 500; margin-bottom: 8px;">'
            '⚠️ <b>Gemini AI:</b> Offline / Fallback Heuristic Mode'
            '</div>',
            unsafe_allow_html=True
        )

    with st.expander("⚙️ Change / Override API Key", expanded=not has_env_key):
        api_key_input = st.text_input(
            "Custom Gemini API Key",
            value="",
            type="password",
            placeholder="Paste new key to override..." if has_env_key else "Enter your GEMINI_API_KEY...",
            help="Your key is kept confidential and is never rendered or revealed in the UI."
        )
        if api_key_input and api_key_input != gemini_client.api_key:
            gemini_client.set_api_key(api_key_input)
            st.success("API Key updated for current session!")

    st.markdown("---")

    # Ingestion & Dataset Seeding
    st.markdown("#### ⚡ Data Management")
    if st.button("🚀 Re-Seed & Index Dataset", help="Re-indexes 50 sample resumes and creates sample JDs"):
        with st.spinner("Seeding sample JDs and indexing resumes into ChromaDB..."):
            res = seed_all()
            st.session_state.search_results = []
            st.success(f"Seeded {res['total_resumes_indexed']} candidates across Tech, Finance, Healthcare!")
            st.rerun()

    st.markdown("---")

    # Synthetic Data Disclaimer (Mandatory)
    st.markdown("#### ⚠️ Synthetic Data Notice")
    st.markdown(
        """<div class="disclaimer-box">
        <strong>Research Disclaimer:</strong><br>
        All data in this dataset are synthetically generated for research and testing purposes.
        Any similarity to actual persons, companies, or events is entirely coincidental and unintended.
        </div>""",
        unsafe_allow_html=True
    )


# --- Main Dashboard Header ---
st.markdown('<div class="main-header">HireFlow AI — Recruiter Talent Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Multi-factor semantic RAG pipeline combining ChromaDB vector retrieval with '
    'structured Gemini AI qualitative evaluations.</div>',
    unsafe_allow_html=True
)

# --- Top Navigation Tabs ---
tab_search, tab_eval, tab_compare, tab_ragas, tab_registry, tab_about = st.tabs([
    "🔍 Candidate Search & Matching",
    "🧠 Deep Qualitative Evaluation",
    "⚖️ Candidate Comparison Matrix",
    "📊 RAG Evaluation (Offline & Online)",
    "🗂️ Candidate Registry & Ingestion",
    "ℹ️ System Architecture & ATS Context"
])


# =========================================================================
# TAB 1: SMART CANDIDATE SEARCH & MATCHING
# =========================================================================
with tab_search:
    st.markdown("### 1. Job Description & Role Specifications")

    col_jd_select, col_jd_mode = st.columns([2, 1])
    with col_jd_mode:
        jd_input_mode = st.radio(
            "JD Source",
            ["Pre-Loaded Sample Roles", "Custom JD Text", "Upload JD PDF"],
            horizontal=True
        )

    selected_jd_obj: Optional[JobDescriptionSchema] = None
    jd_text_to_search: str = ""

    with col_jd_select:
        if jd_input_mode == "Pre-Loaded Sample Roles":
            jd_titles = list(sample_jds_map.keys())
            chosen_title = st.selectbox("Select Target Job Description", jd_titles)
            selected_jd_obj = sample_jds_map[chosen_title]
            jd_text_to_search = selected_jd_obj.description_text
            st.session_state.current_jd_title = selected_jd_obj.title
            st.session_state.current_jd_text = jd_text_to_search
        elif jd_input_mode == "Custom JD Text":
            custom_title = st.text_input("Role Title", value="Senior Software Engineer")
            custom_text = st.text_area(
                "Paste Complete Job Description Text",
                height=160,
                placeholder="Paste the full job posting text including responsibilities, required skills, and qualifications..."
            )
            jd_text_to_search = custom_text
            st.session_state.current_jd_title = custom_title
            st.session_state.current_jd_text = custom_text
        else:
            uploaded_jd_file = st.file_uploader("Upload Job Description PDF", type=["pdf"])
            if uploaded_jd_file:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_jd_file.read())
                    tmp_path = tmp_file.name
                jd_text_to_search = extract_text_from_pdf(tmp_path)
                st.session_state.current_jd_title = uploaded_jd_file.name.replace(".pdf", "")
                st.session_state.current_jd_text = jd_text_to_search
                st.success(f"Extracted {len(jd_text_to_search)} characters from uploaded JD!")

    # Display Role Requirements Pills
    if selected_jd_obj:
        with st.expander("📋 View Role Details & Requirements", expanded=False):
            c_d1, c_d2, c_d3 = st.columns(3)
            with c_d1:
                st.write(f"**Company:** {selected_jd_obj.company}")
                st.write(f"**Domain:** {selected_jd_obj.domain}")
            with c_d2:
                st.write(f"**Location:** {selected_jd_obj.location}")
                st.write(f"**Experience:** {selected_jd_obj.experience_required_min} - {selected_jd_obj.experience_required_max} yrs")
            with c_d3:
                st.write(f"**Employment Type:** {selected_jd_obj.employment_type}")
                st.write(f"**Salary:** {selected_jd_obj.salary_range}")

            st.write("**Required Skills:**")
            req_html = "".join([f'<span class="chip-match">{s}</span>' for s in selected_jd_obj.required_skills])
            st.markdown(req_html, unsafe_allow_html=True)

            if selected_jd_obj.preferred_skills:
                st.write("**Preferred Skills:**")
                pref_html = "".join([f'<span class="chip">{s}</span>' for s in selected_jd_obj.preferred_skills])
                st.markdown(pref_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 2. Recruiter Priority Weights & Ranking Filters")

    col_w1, col_w2, col_w3 = st.columns(3)
    with col_w1:
        sem_slider = st.slider("Semantic Alignment Weight", 0.0, 1.0, 0.50, 0.05, help="Vector embedding semantic similarity importance")
    with col_w2:
        skills_slider = st.slider("Skills Overlap Weight", 0.0, 1.0, 0.30, 0.05, help="Ratio of required role skills matched")
    with col_w3:
        exp_slider = st.slider("Experience Match Weight", 0.0, 1.0, 0.20, 0.05, help="Years of experience alignment score")

    # Normalized weights
    weights = PriorityWeights(
        semantic_weight=sem_slider,
        skills_weight=skills_slider,
        experience_weight=exp_slider
    )
    st.caption(f"⚖️ **Normalized Priority Formulation:** Semantic `{weights.semantic_weight*100:.0f}%` + Skills `{weights.skills_weight*100:.0f}%` + Experience `{weights.experience_weight*100:.0f}%` = 100%")

    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        domain_choice = st.selectbox("Filter Domain", ["All", "Finance", "Tech", "Healthcare"])
    with col_f2:
        min_exp_choice = st.number_input("Minimum Years Experience", min_value=0.0, max_value=20.0, value=0.0, step=1.0)
    with col_f3:
        top_k_choice = st.slider("Top Candidates to Retrieve", 3, 15, 5)

    # Search Execution
    if st.button("🚀 Run Intelligent Candidate Match", type="primary"):
        if not jd_text_to_search.strip():
            st.warning("Please provide or select a valid Job Description before running search.")
        else:
            with st.spinner("Executing RAG retrieval across ChromaDB & performing multi-factor evaluation..."):
                active_jd = selected_jd_obj or jd_text_to_search
                results = matcher.match_candidates(
                    job_description=active_jd,
                    priority_weights=weights,
                    top_k=top_k_choice,
                    domain_filter=domain_choice if domain_choice != "All" else None,
                    min_experience_filter=min_exp_choice,
                    evaluate_llm_top_n=3
                )
                st.session_state.search_results = results
                st.session_state.online_telemetry_cache = {}
                if results:
                    st.session_state.selected_candidate_id = results[0].candidate_id
                    st.success(f"Matched {len(results)} top candidates successfully!")
                else:
                    st.info("No candidates matched your exact filter criteria. Try adjusting the domain or experience threshold.")

    # Display Ranked Search Results
    if st.session_state.search_results:
        st.markdown("---")
        st.markdown("### 3. Ranked Candidate Matches")

        # Top Summary Metrics
        metrics_summary = matcher.compute_interpretability_metrics(
            st.session_state.search_results,
            target_domain=selected_jd_obj.domain if selected_jd_obj else None
        )
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric("Shortlist Count", f"{metrics_summary['candidate_count']}")
        with col_m2:
            st.metric("Mean Composite Score", f"{metrics_summary['mean_composite_score']}/100")
        with col_m3:
            st.metric("Avg Semantic Similarity", f"{metrics_summary['avg_semantic_similarity']}%")
        with col_m4:
            st.metric("Avg Skills Match Coverage", f"{metrics_summary['avg_skills_coverage']}%")

        st.markdown("<br>", unsafe_allow_html=True)

        for rank, res in enumerate(st.session_state.search_results, start=1):
            score = res.metrics.composite_score
            rec = res.evaluation.hiring_recommendation if res.evaluation else "Evaluation Ready"

            # Badge Styling
            if "Strong" in rec:
                badge_class = "badge-strong"
            elif "Potential" in rec:
                badge_class = "badge-potential"
            elif "Borderline" in rec:
                badge_class = "badge-borderline"
            else:
                badge_class = "badge-notfit"

            # Compute or retrieve Online Evaluation Telemetry
            cand_id = res.candidate_id
            if cand_id not in st.session_state.online_telemetry_cache:
                cand_doc = vector_store.get_candidate(cand_id)
                doc_text = cand_doc["document"] if cand_doc else res.metadata.summary
                active_title = selected_jd_obj.title if selected_jd_obj else (st.session_state.current_jd_title or "Custom Role")
                active_text = selected_jd_obj.description_text if selected_jd_obj else st.session_state.current_jd_text
                telemetry_res = evaluator.evaluate_online_telemetry(
                    query_title=active_title,
                    query_text=active_text,
                    candidate_result=res,
                    resume_text=doc_text
                )
                st.session_state.online_telemetry_cache[cand_id] = telemetry_res

            online_data = st.session_state.online_telemetry_cache.get(cand_id)

            # Telemetry HTML snippet
            telemetry_html = ""
            if online_data:
                q_cls = "badge-telemetry-high" if "High" in online_data.quality_label else ("badge-telemetry-good" if "Good" in online_data.quality_label else "badge-telemetry-warn")
                telemetry_html = f"""
                <div style="display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; padding-top: 8px; border-top: 1px dashed #E5E7EB; align-items: center;">
                    <span style="font-size: 0.8rem; font-weight: 700; color: #4B5563;">📡 Live RAGAS Telemetry:</span>
                    <span class="badge-telemetry {q_cls}">⭐ {online_data.quality_label}</span>
                    <span class="badge-telemetry badge-telemetry-high">🛡️ Faithfulness: {online_data.faithfulness*100:.0f}%</span>
                    <span class="badge-telemetry badge-telemetry-good">🎯 Relevancy: {online_data.answer_relevancy*100:.0f}%</span>
                    <span style="font-size: 0.75rem; color: #6B7280; margin-left: auto;">⏱️ {online_data.latency_ms}ms</span>
                </div>
                """

            with st.container():
                st.markdown(f"""
                <div class="candidate-card">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span style="font-size: 1.25rem; font-weight: 700; color: #1E3A8A;">#{rank} {res.metadata.name}</span>
                            <span style="margin-left: 10px; color: #6B7280; font-size: 0.95rem;">| {res.metadata.experience_level} ({res.metadata.years_of_experience} yrs) • {res.metadata.domain}</span>
                        </div>
                        <div>
                            <span class="{badge_class}">{rec}</span>
                            <span style="margin-left: 12px; font-size: 1.3rem; font-weight: 800; color: #1E40AF;">{score:.1f}%</span>
                        </div>
                    </div>
                    <div style="margin-top: 8px; color: #4B5563; font-size: 0.88rem;">
                        📍 {res.metadata.location or 'Location Not Specified'} | ✉️ {res.metadata.email or 'N/A'} | 📞 {res.metadata.phone or 'N/A'}
                    </div>
                    {telemetry_html}
                </div>
                """, unsafe_allow_html=True)

                col_details_1, col_details_2, col_details_3 = st.columns([2, 2, 1])
                with col_details_1:
                    st.write("**Matched Skills:**")
                    if res.metrics.matched_skills:
                        matched_html = "".join([f'<span class="chip-match">✓ {s}</span>' for s in res.metrics.matched_skills])
                        st.markdown(matched_html, unsafe_allow_html=True)
                    else:
                        st.caption("No exact keyword skill overlap; semantic match applied.")

                with col_details_2:
                    st.write("**Identified Skill Gaps:**")
                    if res.metrics.missing_skills:
                        missing_html = "".join([f'<span class="chip-missing">✕ {s}</span>' for s in res.metrics.missing_skills[:6]])
                        st.markdown(missing_html, unsafe_allow_html=True)
                    else:
                        st.caption("All role skills covered.")

                with col_details_3:
                    st.write("**Score Breakdown:**")
                    st.caption(f"Semantic: `{res.metrics.semantic_similarity*100:.1f}%`")
                    st.caption(f"Skills: `{res.metrics.skills_match_score*100:.1f}%`")
                    st.caption(f"Experience: `{res.metrics.experience_match_score*100:.1f}%`")

                    if st.button("🔍 Deep Evaluate", key=f"btn_eval_{res.candidate_id}"):
                        st.session_state.selected_candidate_id = res.candidate_id
                        st.success(f"Selected {res.metadata.name}! Navigate to 'Deep Qualitative Evaluation' tab.")

                    if online_data:
                        with st.popover("💬 Recruiter Feedback"):
                            st.write(f"Rate evaluation quality for **{res.metadata.name}**:")
                            c_f1, c_f2 = st.columns(2)
                            with c_f1:
                                if st.button("👍 High Quality", key=f"fb_pos_{res.candidate_id}"):
                                    evaluator.log_recruiter_feedback(online_data.eval_id, rating=5, feedback="Recruiter verified high quality")
                                    st.toast("Feedback logged: High Quality 👍")
                            with c_f2:
                                if st.button("👎 Poor / Flawed", key=f"fb_neg_{res.candidate_id}"):
                                    evaluator.log_recruiter_feedback(online_data.eval_id, rating=1, feedback="Recruiter reported poor fit or hallucination")
                                    st.toast("Feedback logged: Poor Quality 👎")

                st.markdown("---")


# =========================================================================
# TAB 2: IN-DEPTH AI QUALITATIVE EVALUATION
# =========================================================================
with tab_eval:
    st.markdown("### 🧠 AI Qualitative Assessment & Interview Guide")
    st.caption("Detailed role-alignment reasoning and behavioral interview probing questions powered by Gemini API.")

    all_cand_ids = [r.candidate_id for r in st.session_state.search_results] if st.session_state.search_results else []

    if not all_cand_ids:
        st.info("Please execute a candidate search in the 'Candidate Search & Matching' tab to inspect deep evaluations.")
    else:
        # Candidate selection dropdown
        cand_names_map = {r.candidate_id: f"{r.metadata.name} (Score: {r.metrics.composite_score}%)" for r in st.session_state.search_results}
        active_id = st.selectbox(
            "Select Candidate to Inspect",
            options=all_cand_ids,
            format_func=lambda cid: cand_names_map.get(cid, cid),
            index=all_cand_ids.index(st.session_state.selected_candidate_id) if st.session_state.selected_candidate_id in all_cand_ids else 0
        )

        # Retrieve candidate match result
        matched_result = next((r for r in st.session_state.search_results if r.candidate_id == active_id), None)

        if matched_result:
            # Trigger evaluation if not yet generated
            if not matched_result.evaluation:
                with st.spinner(f"Generating structured AI evaluation for {matched_result.metadata.name}..."):
                    cand_doc = vector_store.get_candidate(matched_result.candidate_id)
                    text_doc = cand_doc["document"] if cand_doc else matched_result.metadata.summary
                    active_jd_eval = st.session_state.current_jd_text or (sample_jds_map[list(sample_jds_map.keys())[0]].description_text)
                    matched_result.evaluation = gemini_client.evaluate_candidate(
                        candidate=matched_result.metadata,
                        candidate_resume_text=text_doc,
                        job_description=active_jd_eval
                    )

            ev = matched_result.evaluation

            # Evaluation Scorecard Header
            col_sc1, col_sc2, col_sc3 = st.columns([2, 1, 1])
            with col_sc1:
                st.markdown(f"#### {matched_result.metadata.name} — Talent Profile")
                st.write(f"**Experience:** {matched_result.metadata.years_of_experience} years ({matched_result.metadata.experience_level}) | **Domain:** {matched_result.metadata.domain}")
                st.write(f"**Education:** {matched_result.metadata.education}")
                if matched_result.metadata.summary:
                    st.caption(f"*{matched_result.metadata.summary}*")
            with col_sc2:
                st.metric("Overall Fit Score", f"{ev.overall_fit_score:.1f}/100")
            with col_sc3:
                st.metric("Model Confidence", f"{ev.confidence_score * 100:.0f}%")
                st.markdown(f"**Hiring Stance:** `{ev.hiring_recommendation}`")

            st.markdown("---")

            # Strengths vs Gaps Breakdown
            col_str, col_gap = st.columns(2)
            with col_str:
                st.markdown("##### 🌟 Key Technical & Experiential Strengths")
                for s in ev.key_strengths:
                    st.markdown(f"- ✅ **{s}**")

            with col_gap:
                st.markdown("##### ⚠️ Notable Gaps & Skill Deficits")
                for g in ev.gaps_and_weaknesses:
                    st.markdown(f"- 🔍 **{g}**")

            st.markdown("---")

            # Detailed Role Alignment Reasoning
            st.markdown("##### 📝 Qualitative Role Alignment Analysis")
            st.info(ev.role_alignment_analysis)

            # Tailored Interview Questions
            st.markdown("##### 🎯 Targeted Interview Probing Questions")
            st.caption("Use these role-specific questions during screening to validate gaps and verify strengths:")
            for i, q in enumerate(ev.suggested_interview_questions, start=1):
                st.checkbox(f"**Q{i}:** {q}", key=f"q_{active_id}_{i}")


# =========================================================================
# TAB 3: CANDIDATE COMPARISON MATRIX
# =========================================================================
with tab_compare:
    st.markdown("### ⚖️ Multi-Candidate Side-by-Side Comparison")
    st.caption("Compare 2 to 4 shortlisted candidates across scores, skills, and qualifications.")

    if not st.session_state.search_results or len(st.session_state.search_results) < 2:
        st.info("Execute a search with at least 2 candidate results to view the comparison matrix.")
    else:
        cand_choices = [r.candidate_id for r in st.session_state.search_results]
        name_lookup = {r.candidate_id: r.metadata.name for r in st.session_state.search_results}

        selected_compare_ids = st.multiselect(
            "Select 2 to 4 candidates to compare:",
            options=cand_choices,
            default=cand_choices[:min(3, len(cand_choices))],
            format_func=lambda cid: name_lookup.get(cid, cid)
        )

        if len(selected_compare_ids) < 2:
            st.warning("Please select at least 2 candidates to compare.")
        else:
            selected_results = [r for r in st.session_state.search_results if r.candidate_id in selected_compare_ids]

            # Construct comparison table
            comp_data = []
            for r in selected_results:
                comp_data.append({
                    "Candidate": r.metadata.name,
                    "Composite Score": f"{r.metrics.composite_score}%",
                    "Semantic Similarity": f"{r.metrics.semantic_similarity*100:.1f}%",
                    "Skills Match": f"{r.metrics.skills_match_score*100:.1f}%",
                    "Experience": f"{r.metadata.years_of_experience} yrs ({r.metadata.experience_level})",
                    "Domain": r.metadata.domain,
                    "Recommendation": r.evaluation.hiring_recommendation if r.evaluation else "Pending",
                    "Matched Skills Count": len(r.metrics.matched_skills),
                    "Missing Skills Count": len(r.metrics.missing_skills)
                })

            comp_df = pd.DataFrame(comp_data)
            st.dataframe(comp_df, width="stretch")

            # Comparative Visual Cards
            cols = st.columns(len(selected_results))
            for i, r in enumerate(selected_results):
                with cols[i]:
                    st.markdown(f"#### {r.metadata.name}")
                    st.metric("Composite Fit", f"{r.metrics.composite_score}%")
                    st.caption(f"**Experience:** {r.metadata.years_of_experience} yrs | **Level:** {r.metadata.experience_level}")
                    st.write("**Top Skills:**")
                    skills_chip = "".join([f'<span class="chip">{s}</span>' for s in r.metadata.skills[:5]])
                    st.markdown(skills_chip, unsafe_allow_html=True)


# =========================================================================
# TAB 4: RAG EVALUATION CENTER (OFFLINE BENCHMARKING & ONLINE TELEMETRY)
# =========================================================================
with tab_ragas:
    st.markdown("### 📊 RAG Evaluation Center — RAGAS Quality Intelligence")
    st.caption(
        "Dual-mode evaluation architecture strictly powered by Google Gemini API (`google-genai`) and local storage. "
        "Benchmark retrieval accuracy against ground-truth golden datasets and monitor real-time online query quality."
    )

    ragas_sub1, ragas_sub2, ragas_sub3 = st.tabs([
        "🎯 Offline Golden Benchmarking",
        "📡 Online Live Telemetry & Quality",
        "📂 Golden Benchmark Dataset Inspector"
    ])

    # ---------------------------------------------------------------------
    # SUB-TAB 1: OFFLINE GOLDEN BENCHMARKING
    # ---------------------------------------------------------------------
    with ragas_sub1:
        st.markdown("#### 🎯 Golden Dataset Benchmark Suite")
        st.markdown(
            "Evaluates HireFlow AI's hybrid vector retrieval and LLM evaluation against curated golden reference test cases "
            "across Tech, Finance, and Healthcare using **Ragas Evaluation Metrics**."
        )

        # Benchmark Trigger Controls
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])
        with col_ctrl1:
            benchmark_notes = st.text_input("Benchmark Run Notes / Description", value="Production benchmark evaluation")
        with col_ctrl2:
            bench_top_k = st.number_input("Benchmark Top-K Candidates", min_value=1, max_value=10, value=5)
        with col_ctrl3:
            st.write("")
            st.write("")
            run_bench_btn = st.button("▶️ Run Offline Benchmark", type="primary", use_container_width=True)

        if run_bench_btn:
            with st.spinner("Executing RAGAS benchmark across golden dataset (retrieval + evaluation)..."):
                report = evaluator.evaluate_offline_benchmark(top_k=int(bench_top_k), notes=benchmark_notes)
                st.session_state.benchmark_report = report
                st.success(f"Benchmark {report.run_id} completed successfully!")

        # Display Latest Benchmark Run KPIs
        offline_history = evaluator.get_offline_history()
        latest_run = None
        if not offline_history.empty:
            latest_run = offline_history.iloc[-1]

        if latest_run is not None:
            st.markdown(f"##### 📈 Latest Benchmark Results (`{latest_run['run_id']}` • {latest_run['timestamp']})")
            col_b1, col_b2, col_b3, col_b4, col_b5 = st.columns(5)
            with col_b1:
                st.metric("Overall Ragas Score", f"{float(latest_run['overall_ragas_score'])*100:.1f}%")
            with col_b2:
                st.metric("Context Precision", f"{float(latest_run['avg_context_precision'])*100:.1f}%")
            with col_b3:
                st.metric("Context Recall", f"{float(latest_run['avg_context_recall'])*100:.1f}%")
            with col_b4:
                st.metric("Faithfulness", f"{float(latest_run['avg_faithfulness'])*100:.1f}%")
            with col_b5:
                st.metric("Answer Relevancy", f"{float(latest_run['avg_answer_relevancy'])*100:.1f}%")

            # Metrics Breakdown Chart
            st.markdown("<br>", unsafe_allow_html=True)
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                st.markdown("###### 📊 Metric Balance Overview")
                metrics_df = pd.DataFrame({
                    "Metric": ["Context Precision", "Context Recall", "Faithfulness", "Answer Relevancy", "Ragas Score"],
                    "Score (%)": [
                        float(latest_run['avg_context_precision']) * 100,
                        float(latest_run['avg_context_recall']) * 100,
                        float(latest_run['avg_faithfulness']) * 100,
                        float(latest_run['avg_answer_relevancy']) * 100,
                        float(latest_run['overall_ragas_score']) * 100
                    ]
                }).set_index("Metric")
                st.bar_chart(metrics_df, color="#3B82F6")

            with col_chart2:
                st.markdown("###### ⏱️ Historical Score Trend")
                if len(offline_history) > 1:
                    trend_df = offline_history[["timestamp", "overall_ragas_score", "avg_faithfulness", "avg_answer_relevancy"]].copy()
                    trend_df["overall_ragas_score"] = trend_df["overall_ragas_score"].astype(float) * 100
                    trend_df["avg_faithfulness"] = trend_df["avg_faithfulness"].astype(float) * 100
                    trend_df["avg_answer_relevancy"] = trend_df["avg_answer_relevancy"].astype(float) * 100
                    st.line_chart(trend_df.set_index("timestamp"))
                else:
                    st.info("Run additional benchmarks to visualize historical score progression over time.")

            # Detailed Sample Results
            if st.session_state.benchmark_report:
                with st.expander("🔍 View Per-Sample Detailed Benchmark Scores", expanded=False):
                    details_data = []
                    for s in st.session_state.benchmark_report.sample_results:
                        details_data.append({
                            "Sample ID": s.sample_id,
                            "Job Title": s.job_title,
                            "Domain": s.domain,
                            "Context Precision": f"{s.context_precision*100:.1f}%",
                            "Context Recall": f"{s.context_recall*100:.1f}%",
                            "Faithfulness": f"{s.faithfulness*100:.1f}%",
                            "Answer Relevancy": f"{s.answer_relevancy*100:.1f}%",
                            "Ragas Score": f"{s.ragas_score*100:.1f}%",
                            "Latency (ms)": s.latency_ms,
                            "Top Retrieved IDs": ", ".join(s.retrieved_candidate_ids[:3])
                        })
                    st.dataframe(pd.DataFrame(details_data), width="stretch")

            # Historical Runs Table
            st.markdown("###### 📜 Benchmark Run History Log")
            st.dataframe(offline_history, width="stretch")
        else:
            st.info("No benchmark history found. Click 'Run Offline Benchmark' to generate your initial quality baseline.")

    # ---------------------------------------------------------------------
    # SUB-TAB 2: ONLINE LIVE TELEMETRY & QUALITY
    # ---------------------------------------------------------------------
    with ragas_sub2:
        st.markdown("#### 📡 Real-Time Query Quality Telemetry (Reference-Free)")
        st.markdown(
            "Monitors candidate evaluation quality on live recruiter queries in real-time, verifying factual groundedness "
            "(faithfulness) in resume documents and relevancy to role specifications."
        )

        telemetry_summary = evaluator.get_online_telemetry_summary()
        col_t1, col_t2, col_t3, col_t4, col_t5 = st.columns(5)
        with col_t1:
            st.metric("Total Queries Evaluated", f"{telemetry_summary['total_evaluations']}")
        with col_t2:
            st.metric("Live Faithfulness", f"{telemetry_summary['avg_faithfulness']*100:.1f}%")
        with col_t3:
            st.metric("Live Answer Relevancy", f"{telemetry_summary['avg_answer_relevancy']*100:.1f}%")
        with col_t4:
            st.metric("High Quality Match Rate", f"{telemetry_summary['high_quality_rate']}%")
        with col_t5:
            st.metric("P95 Latency", f"{telemetry_summary['p95_latency_ms']}ms")

        st.markdown("<br>", unsafe_allow_html=True)

        telemetry_logs = evaluator.get_online_telemetry_logs(limit=200)
        if not telemetry_logs.empty and len(telemetry_logs) > 0:
            col_tf1, col_tf2 = st.columns([1, 3])
            with col_tf1:
                quality_filter = st.selectbox(
                    "Filter by Quality Tier",
                    ["All Tiers", "High Quality", "Good Fit", "Borderline", "Low Quality"],
                    key="telemetry_quality_filter"
                )

            filtered_logs = telemetry_logs.copy()
            if quality_filter != "All Tiers":
                filtered_logs = filtered_logs[filtered_logs["quality_label"] == quality_filter]

            st.dataframe(filtered_logs, width="stretch")

            # CSV Download Button
            csv_logs = filtered_logs.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="💾 Export Live Telemetry Logs (CSV)",
                data=csv_logs,
                file_name="hireflow_online_telemetry_logs.csv",
                mime="text/csv"
            )
        else:
            st.info("No live telemetry logs recorded yet. Execute searches in the 'Candidate Search & Matching' tab to generate live telemetry.")

    # ---------------------------------------------------------------------
    # SUB-TAB 3: GOLDEN BENCHMARK DATASET INSPECTOR
    # ---------------------------------------------------------------------
    with ragas_sub3:
        st.markdown("#### 📂 Golden Evaluation Dataset Inspector")
        st.caption("Curated multi-domain test cases with expected candidates, resume context snippets, and reference rationales.")

        golden_samples = evaluator.load_golden_dataset()
        col_g1, col_g2 = st.columns([3, 1])
        with col_g1:
            st.write(f"**Total Benchmark Samples:** `{len(golden_samples)}` across Tech, Finance, and Healthcare")
        with col_g2:
            if st.button("🔄 Re-Generate Golden Dataset", key="btn_regen_golden"):
                from src.seed_data import generate_golden_eval_dataset
                generate_golden_eval_dataset()
                st.success("Golden dataset re-seeded successfully!")
                st.rerun()

        samples_summary = []
        for s in golden_samples:
            samples_summary.append({
                "Sample ID": s.sample_id,
                "Job Title": s.job_title,
                "Domain": s.domain,
                "Expected Candidate IDs": ", ".join(s.expected_candidate_ids),
                "Context Count": len(s.reference_contexts)
            })
        st.dataframe(pd.DataFrame(samples_summary), width="stretch")

        st.markdown("##### 🔍 Inspect Sample Details")
        selected_sample_id = st.selectbox(
            "Select Benchmark Sample to Inspect",
            options=[s.sample_id for s in golden_samples],
            format_func=lambda sid: f"{sid} ({next((s.job_title for s in golden_samples if s.sample_id == sid), '')})"
        )
        sample_obj = next((s for s in golden_samples if s.sample_id == selected_sample_id), None)
        if sample_obj:
            with st.container():
                st.write("**JD Query Text:**")
                st.code(sample_obj.query_text, language="text")

                st.write("**Reference Ground-Truth Rationale:**")
                st.info(sample_obj.reference_ground_truth)

                st.write("**Reference Context Snippets:**")
                for i, ctx in enumerate(sample_obj.reference_contexts, 1):
                    st.caption(f"Context Snippet #{i}:")
                    st.text(ctx)


# =========================================================================
# TAB 5: CANDIDATE REGISTRY & PDF INGESTION
# =========================================================================
with tab_registry:
    st.markdown("### 🗂️ Candidate Registry & Document Ingestion")

    # Ingestion Section
    with st.expander("📤 Upload & Ingest New Candidate Resume (PDF)", expanded=False):
        uploaded_resumes = st.file_uploader(
            "Select Candidate Resume PDFs",
            type=["pdf"],
            accept_multiple_files=True
        )

        if uploaded_resumes:
            if st.button("📥 Parse & Index Uploaded Resumes"):
                with st.spinner("Processing PDF text, parsing metadata, and generating embeddings..."):
                    new_metas = []
                    new_ids = []
                    new_embs = []
                    new_docs = []

                    target_res_dir = Path(settings.RESUMES_DIR)
                    target_res_dir.mkdir(parents=True, exist_ok=True)

                    for up_file in uploaded_resumes:
                        dest = target_res_dir / up_file.name
                        with open(dest, "wb") as f_out:
                            f_out.write(up_file.read())

                        extracted_text = extract_text_from_pdf(dest)
                        if extracted_text.strip():
                            meta = parse_resume_text(extracted_text, file_path=str(dest))
                            emb = gemini_client.get_document_embedding(extracted_text)

                            new_ids.append(meta.candidate_id)
                            new_embs.append(emb)
                            new_docs.append(extracted_text)
                            new_metas.append(meta)

                    if new_ids:
                        vector_store.upsert_batch(new_ids, new_embs, new_docs, new_metas)
                        registry.add_batch(new_metas)
                        st.success(f"Successfully parsed and indexed {len(new_ids)} new resumes!")
                        st.rerun()

    st.markdown("---")

    # Registry Table & Filtering
    st.markdown("#### 📋 Stored Candidate Profiles")

    col_rf1, col_rf2, col_rf3 = st.columns(3)
    with col_rf1:
        reg_domain = st.selectbox("Registry Domain Filter", ["All", "Finance", "Tech", "Healthcare"], key="reg_domain_select")
    with col_rf2:
        reg_search_query = st.text_input("Search Name or Skill", placeholder="e.g. CPA, Python, Accountant")
    with col_rf3:
        reg_min_exp = st.slider("Filter Minimum Experience", 0.0, 15.0, 0.0, 0.5, key="reg_min_exp_slider")

    # Filter dataframe
    raw_df = registry.df.copy()
    if not raw_df.empty:
        filtered_df = raw_df.copy()
        if reg_domain != "All":
            filtered_df = filtered_df[filtered_df["domain"] == reg_domain]
        if reg_min_exp > 0:
            filtered_df = filtered_df[filtered_df["years_of_experience"] >= reg_min_exp]
        if reg_search_query.strip():
            q_lower = reg_search_query.lower()
            filtered_df = filtered_df[
                filtered_df["name"].str.lower().str.contains(q_lower, na=False) |
                filtered_df["skills"].apply(lambda slist: any(q_lower in str(s).lower() for s in (slist if isinstance(slist, list) else [])))
            ]

        # Format display dataframe
        display_df = filtered_df[[
            "candidate_id", "name", "domain", "years_of_experience",
            "experience_level", "location", "email", "skills"
        ]].copy()
        display_df["skills"] = display_df["skills"].apply(lambda s: ", ".join(s) if isinstance(s, list) else str(s))

        st.dataframe(display_df, width="stretch")
        st.caption(f"Showing {len(display_df)} of {len(raw_df)} candidates in registry.")

        # CSV Export
        csv_data = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="💾 Export Filtered Candidates to CSV",
            data=csv_data,
            file_name="hireflow_shortlist.csv",
            mime="text/csv"
        )
    else:
        st.info("Registry is currently empty. Click 'Re-Seed & Index Dataset' in the sidebar to populate.")


# =========================================================================
# TAB 6: SYSTEM ARCHITECTURE & ATS PROBLEM STATEMENT
# =========================================================================
with tab_about:
    st.markdown("### ℹ️ Problem Statement & RAG Architecture Walkthrough")

    st.markdown("""
    #### 1. Why Traditional Keyword ATS Systems Fail
    Traditional Applicant Tracking Systems (ATS) rely on deterministic **keyword matching**. This approach introduces massive real-world inefficiencies:
    - **False Negatives:** Overlooks qualified candidates who use synonymous terminology (e.g. *Financial Reporting* vs *Balance Sheet Consolidation*, or *Microservices* vs *Distributed Backends*).
    - **Opaque Scoring:** Legacy systems output arbitrary percentage scores without explaining *why* a candidate was ranked high or low.
    - **Inability to Adapt:** Traditional keyword filters cannot adjust dynamically when hiring priorities shift (e.g., valuing deep domain knowledge over raw years of experience).
    - **Recruiter Burnout:** Manual resume screening consumes hours of recruiter time, leading to delayed hiring cycles and high cost-per-hire.

    ---

    #### 2. The HireFlow AI Solution: Retrieval-Augmented Generation (RAG)
    HireFlow AI solves these challenges through a two-stage hybrid RAG pipeline:
    1. **Stage 1: High-Recall Semantic Vector Retrieval**
       - Job descriptions and resumes are embedded into high-dimensional semantic space using `gemini-embedding-001` with `task_type="RETRIEVAL_QUERY"` and `RETRIEVAL_DOCUMENT`.
       - Local **ChromaDB** computes cosine distance to retrieve semantically aligned candidates even with differing vocabularies.
    2. **Stage 2: Multi-Factor Priority Re-weighting**
       - Recruiter-controlled dynamic sliders balance semantic alignment, explicit skills overlap, and experience criteria.
    3. **Stage 3: Deep Qualitative LLM Reasoning**
       - Top ranked candidates are evaluated by **Gemini AI** with strict Pydantic JSON schemas.
       - Generates explainable hiring recommendations, specific strengths, weaknesses/gaps, and tailored interview probing questions.

    ---

    #### 3. Interpretability & Evaluation Metrics Defined
    - **Precision@K:** Proportion of top-K candidates that strictly match the expected domain or required criteria.
    - **Semantic Similarity ($S_{\\text{semantic}}$):** Cosine similarity between JD query vector and candidate resume vector.
    - **Skills Overlap Ratio ($S_{\\text{skills}}$):** Proportion of required technical skills present in the parsed resume.
    - **Experience Match ($S_{\\text{exp}}$):** Ratio of candidate experience to minimum role requirements.
    - **Composite Weighted Score:**
    """)

    st.latex(r"\text{Composite Score} = 100 \times \left(w_{\text{semantic}} S_{\text{semantic}} + w_{\text{skills}} S_{\text{skills}} + w_{\text{exp}} S_{\text{exp}}\right)")

    st.markdown("""
    ---
    #### 4. Synthetic Research Dataset Notice
    > *All data in this dataset are synthetically generated for research and testing purposes. Any similarity to actual persons, companies, or events is entirely coincidental and unintended.*
    """)


# --- Footer ---
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #9CA3AF; font-size: 0.8rem;">'
    'HireFlow AI — Built with Python 3.12+, Streamlit, ChromaDB, Pandas, and Gemini API (`google-genai`). '
    'All dataset content is synthetically generated.'
    '</div>',
    unsafe_allow_html=True
)
