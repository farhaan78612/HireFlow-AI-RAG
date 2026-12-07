# HireFlow AI — Intelligent Candidate Search and Evaluation

[![Python Version](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-Streamlit-red.svg)](https://streamlit.io/)
[![Vector Database](https://img.shields.io/badge/vector%20store-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![LLM & Embeddings](https://img.shields.io/badge/AI-Google%20Gemini-orange.svg)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Synthetic Data Disclaimer:**  
> *All data in this dataset are synthetically generated for research and testing purposes. Any similarity to actual persons, companies, or events is entirely coincidental and unintended.*

---

## 1. Project Context & Problem Statement

In modern recruitment, finding the right talent quickly is decisive for organizational success. Traditional Applicant Tracking Systems (ATS) rely primarily on **keyword-based filtering**. However, this legacy approach introduces severe inefficiencies:

- **Rigid Keyword Matching:** Qualified candidates who use synonymous or differing terminology (e.g., *"Financial Statement Preparation"* vs. *"GAAP Balance Sheet Consolidation"*, or *"Distributed Microservices"* vs. *"Cloud Backends"*) are automatically disqualified.
- **Time-Consuming Manual Screening:** Recruiters must manually review dozens or hundreds of resumes to identify genuine role alignment, significantly inflating hiring cycles.
- **Lack of Qualitative Insights:** Traditional systems supply arbitrary numeric scores with zero explanation of *why* a candidate was shortlisted or rejected.
- **No Adaptability:** Keyword filters cannot adapt to shifting role priorities, such as weighting deep specialized skills over raw years of experience.

### Organizational Value
**HireFlow AI** addresses these challenges by uniting **semantic vector retrieval (RAG)** with **Generative AI qualitative reasoning (`google-genai`)**:
- **Shortens Hiring Cycles:** Instant semantic ranking across candidate pools.
- **Improves Match Quality & Retention:** Connects candidates based on contextual experience rather than rigid keyword frequency.
- **Reduces Recruiter Workload:** Delivers explainable hiring recommendations, strengths, weakness/gap analyses, and targeted interview probing questions.
- **Supports Data-Backed Decisions:** Multi-factor priority weighting lets hiring managers calibrate scoring across Tech, Finance, Healthcare, and general corporate roles.

---

## 2. System Architecture & RAG Pipeline

```text
[Job Description (JD)]
      │
      ▼
[Gemini Text Embedding] (task_type="RETRIEVAL_QUERY", output_dimensionality=768)
      │
      ▼
[ChromaDB Vector Store] ◄── [Resume Embeddings Store (data/chroma_db)]
      │                     (task_type="RETRIEVAL_DOCUMENT", output_dimensionality=768)
      ▼ (Top-K Semantic Retrieval)
[Candidate Matcher & Priority Scoring Engine]
      ├── Semantic Similarity Score (Cosine)
      ├── Skills Overlap Metric (Set Theory / Jaccard)
      └── Experience Alignment (Years of Experience vs Role Expectations)
      │
      ▼ (Top Ranked Candidates)
[Gemini LLM Evaluator] (`google-genai` with Pydantic response_schema)
      │  └── Structured Qualitative JSON Output:
      │      - Overall Fit Score (0-100) & Confidence Score (0.0-1.0)
      │      - Recommendation: Strong Match / Potential Match / Borderline / Not a Fit
      │      - Key Strengths (3-5 items)
      │      - Gaps & Weaknesses (2-4 items)
      │      - Detailed Role Alignment Narrative
      │      - Tailored Interview Probing Questions (3 items)
      ▼
[Streamlit Recruiter Dashboard (app.py)]
      ├── Dynamic Priority Weight Sliders (Semantic / Skills / Experience)
      ├── Candidate Match Cards & Scorecards
      ├── Multi-Candidate Comparison Matrix
      ├── Candidate Registry Management (Pandas CSV & Filters)
      └── PDF Resume Ingestion & Seed Data Pipeline
```

---

## 3. Technology Stack

- **Python 3.12+**
- **`google-genai`**: Official Google Gemini SDK for `gemini-embedding-001` (embeddings with `output_dimensionality=768`) and structured LLM evaluations with `Pydantic` `response_schema`.
- **`ragas` & `datasets`**: Production RAG evaluation engine covering offline golden benchmarks and live online search telemetry.
- **`chromadb`**: Local persistent vector database (`chromadb.PersistentClient(path="./data/chroma_db")`) storing resume vectors and metadata on disk.
- **`pandas`**: Tabular candidate metadata registry (`data/candidate_registry.csv`), search filtering, summary analytics, evaluation history, and CSV export.
- **`streamlit`**: Clean, responsive, full-featured recruiter UI (`app.py`).
- **`pydantic` & `pydantic-settings`**: Robust schema validation for parsed resumes, priority weights, structured JSON AI evaluations, evaluation benchmarks, and `.env` config.
- **`python-dotenv`**: Securely loads environment variables.
- **`pypdf` & `fpdf2`**: PDF resume text extraction and synthetic resume generation.
- **`pytest`**: Unit and integration test suite.

---

## 4. RAGAS Evaluation Pipeline (Offline & Online)

HireFlow AI incorporates an enterprise-grade evaluation pipeline powered by **Ragas** and **Gemini**:

### A. Offline Golden Dataset Benchmarking
- **Curated Golden Test Suite (`data/eval_golden_dataset.json`):** Evaluates multi-domain roles across Tech, Finance, and Healthcare with ground-truth candidate rankings, reference resume contexts, and gold-standard hiring rationales.
- **RAGAS Core Metrics:**
  - **Context Precision:** Measures whether expected top candidates and relevant resume context are retrieved at the top ranks.
  - **Context Recall:** Measures whether all required qualification criteria are captured in the retrieved candidate pool.
  - **Faithfulness:** Verifies that candidate evaluations are strictly grounded in resume text (zero hallucinations).
  - **Answer Relevancy:** Measures how well the qualitative evaluation directly addresses role requirements.
  - **Ragas Score:** Consolidated harmonic/composite evaluation score.
- **Historical Run Tracking (`data/offline_eval_history.csv`):** Persists all benchmark runs over time with interactive trend visualization in the Streamlit dashboard.

### B. Online Live Quality Telemetry (Reference-Free)
- **Real-Time Candidate Telemetry:** Evaluates live recruiter searches on the fly without ground truth, scoring live **Faithfulness** and **Answer Relevancy**.
- **Interactive Quality Badges:** Renders real-time telemetry pills directly on candidate cards (`⭐ High Quality`, `🛡️ Faithfulness: 94%`, `🎯 Relevancy: 91%`).
- **Recruiter Feedback Logging (`data/online_eval_logs.csv`):** Captures recruiter 1-click ratings (👍 / 👎) and qualitative review notes for continuous alignment.

---

## 5. Project Directory Structure

```text
hireflow-ai/
├── .env.example                     # Sample environment variables file
├── .gitignore                       # Git ignore for venv, cache, chroma_db
├── requirements.txt                 # Exact pinned dependencies
├── pytest.ini                       # Pytest configuration
├── README.md                        # Documentation, problem statement, setup, architecture
├── app.py                           # Main Streamlit recruiter dashboard
├── src/
│   ├── __init__.py
│   ├── config.py                    # Pydantic Settings & environment variable loader
│   ├── schemas.py                   # Pydantic models (CandidateMetadata, PriorityWeights, CandidateEvaluation)
│   ├── parser.py                    # PDF text extraction, metadata parsing & Pandas registry manager
│   ├── vector_store.py              # ChromaDB PersistentClient wrapper (upsert, query, delete, count)
│   ├── gemini_client.py             # Gemini embeddings & structured JSON evaluation with backoff retry
│   ├── matcher.py                   # RAG matching pipeline, composite score calculation & interpretability metrics
│   ├── evaluator.py                 # RAGAS evaluation engine (Gemini adapters, offline benchmarker, online telemetry)
│   └── seed_data.py                 # Synthetic resume ingestion, sample JDs & golden dataset generator
├── data/
│   ├── chroma_db/                   # Persistent ChromaDB vector database directory
│   ├── resumes/                     # Extracted and ingested PDF resumes
│   ├── sample_jds/                  # Sample domain JDs (.json): Tech, Finance, Healthcare
│   ├── candidate_registry.csv       # Pandas structured candidate metadata store
│   ├── eval_golden_dataset.json     # Curated golden benchmark evaluation dataset
│   ├── offline_eval_history.csv     # Historical offline benchmark runs
│   └── online_eval_logs.csv         # Real-time online search quality telemetry logs
└── tests/
    ├── test_parser.py               # Tests for PDF extraction and registry management
    ├── test_vector_store.py         # Tests for ChromaDB persistence, upsert, and querying
    ├── test_matcher.py              # Tests for score weighting, metrics, and ranking logic
    └── test_evaluator.py            # Tests for RAGAS schemas, offline benchmarking & online telemetry
```

---

## 6. Installation & Setup

### 1. Clone & Enter Project Directory
```bash
git clone <repository-url>
cd "Case Study"
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Key
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
EMBEDDING_MODEL=gemini-embedding-001
LLM_MODEL=gemini-2.5-flash
CHROMA_PERSIST_DIR=./data/chroma_db
REGISTRY_CSV_PATH=./data/candidate_registry.csv
RESUMES_DIR=./data/resumes
SAMPLE_JDS_DIR=./data/sample_jds
```

*(Note: If no API key is provided, HireFlow AI seamlessly falls back to offline heuristic mode, ensuring complete UI functionality and test passability.)*

---

## 6. Seed the Dataset

To seed the initial sample job descriptions and index the bundled 50 synthetic resumes into ChromaDB and the Pandas registry:

```bash
python -m src.seed_data
```

---

## 7. Launch the Recruiter Dashboard

Start the Streamlit application:

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

---

## 8. Recruiter Dashboard Features & Walkthrough

1. **🔍 Candidate Search & Matching**:
   - Choose from pre-loaded job descriptions (Finance: *Senior Accountant*, Tech: *Senior ML Engineer*, Healthcare: *Clinical Data Specialist*, Tech: *Full Stack Engineer*) or paste/upload a custom JD.
   - Adjust dynamic sliders for **Semantic Alignment**, **Skills Overlap**, and **Experience Match**.
   - Filter by Domain (Tech, Finance, Healthcare) or Minimum Years of Experience.
   - View top-K ranked candidates with Composite Score, matched vs missing skill badges, and score breakdowns.

2. **🧠 Deep Qualitative AI Evaluation**:
   - Select any candidate to review their structured AI assessment.
   - Review **Overall Fit Score**, **Model Confidence Level**, and **Hiring Recommendation** badge.
   - Side-by-side **Key Strengths** vs **Identified Gaps & Weaknesses**.
   - Review detailed narrative role alignment reasoning.
   - Check off tailored behavioral and technical interview probing questions.

3. **⚖️ Candidate Comparison Matrix**:
   - Compare 2 to 4 shortlisted candidates side-by-side in a unified table.

4. **🗂️ Candidate Registry & Ingestion**:
   - Filter and search the complete candidate registry via Pandas.
   - Upload new candidate PDF resumes for immediate text extraction, metadata parsing, and ChromaDB vector indexing.
   - Export filtered candidate shortlists directly to CSV.

5. **ℹ️ System Architecture & ATS Problem Statement**:
   - Interactive reference explaining the ATS failure modes, the RAG mathematical formula, and metric definitions.

---

## 9. Running Automated Tests

Run the automated test suite with `pytest`:

```bash
pytest
```

All 8 tests verify parser logic, ChromaDB persistence and cosine querying, priority weight normalization, skills overlap calculation, and interpretability metrics.
