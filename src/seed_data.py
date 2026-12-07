import os
import sys
import shutil
import json
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import List, Dict, Any, Optional
from fpdf import FPDF

from src.config import settings
from src.schemas import CandidateMetadata, JobDescriptionSchema
from src.parser import extract_text_from_pdf, parse_resume_text, CandidateRegistry
from src.vector_store import ResumeVectorStore
from src.gemini_client import GeminiClient


# Realistic Sample Job Descriptions
SAMPLE_JDS: List[Dict[str, Any]] = [
    {
        "job_id": "jd_senior_accountant_01",
        "title": "Senior Accountant",
        "company": "TechFlow Solutions Inc.",
        "domain": "Finance",
        "location": "San Francisco, CA (Hybrid)",
        "employment_type": "Full-time",
        "salary_range": "$75,000 - $95,000",
        "experience_required_min": 3.0,
        "experience_required_max": 5.0,
        "required_skills": [
            "Financial Reporting", "GAAP", "Tax Preparation", "Accounts Payable",
            "Accounts Receivable", "Bank Reconciliation", "Excel", "QuickBooks"
        ],
        "preferred_skills": [
            "CPA", "SAP", "Oracle", "Variance Analysis", "Financial Modeling"
        ],
        "responsibilities": [
            "Prepare and review monthly, quarterly, and annual financial statements",
            "Manage month-end and year-end closing processes",
            "Prepare journal entries and perform account reconciliations",
            "Ensure GAAP compliance and collaborate with external auditors",
            "Process payroll and assist with budget variance analysis"
        ],
        "description_text": """SENIOR ACCOUNTANT POSITION
Company: TechFlow Solutions Inc. Location: San Francisco, CA (Hybrid - 3 days in office)
Salary Range: $75,000 - $95,000. Experience Required: 3-5 years.
We are seeking a highly skilled Senior Accountant to join our dynamic finance team.
Responsibilities: Prepare and review financial statements, manage month-end and year-end closing,
perform bank reconciliations, ensure GAAP compliance, prepare tax returns, and assist with financial modeling.
Required Skills: Bachelor's in Accounting/Finance, 3-5 years experience, GAAP knowledge, advanced Excel,
QuickBooks, tax preparation, general ledger, accounts payable and receivable."""
    },
    {
        "job_id": "jd_ml_engineer_02",
        "title": "Senior Machine Learning Engineer",
        "company": "Apex Neural Labs",
        "domain": "Tech",
        "location": "Remote / New York, NY",
        "employment_type": "Full-time",
        "salary_range": "$145,000 - $185,000",
        "experience_required_min": 4.0,
        "experience_required_max": 8.0,
        "required_skills": [
            "Python", "PyTorch", "LLMs", "RAG", "Vector Databases", "ChromaDB",
            "Docker", "FastAPI", "Machine Learning"
        ],
        "preferred_skills": [
            "Kubernetes", "AWS", "NLP", "Fine-tuning", "CI/CD", "Deep Learning"
        ],
        "responsibilities": [
            "Architect and deploy production-grade Retrieval-Augmented Generation (RAG) pipelines",
            "Optimize vector database retrieval, embeddings, and context-window reranking",
            "Build scalable microservices and APIs with FastAPI, Docker, and Kubernetes",
            "Evaluate model performance, latency, and token efficiency for enterprise LLM systems"
        ],
        "description_text": """SENIOR MACHINE LEARNING ENGINEER (RAG & LLMS)
Company: Apex Neural Labs. Location: Remote / New York, NY. Experience: 4-8 years.
We are building state-of-the-art enterprise generative AI solutions.
Responsibilities: Design and implement high-performance RAG pipelines, fine-tune transformer models,
deploy low-latency inference services with FastAPI and Docker, and optimize semantic search across vector stores.
Required Skills: Python, PyTorch, Large Language Models (LLMs), RAG architectures, Vector Databases (ChromaDB),
REST APIs, Git, and cloud infrastructure."""
    },
    {
        "job_id": "jd_clinical_data_specialist_03",
        "title": "Clinical Data Specialist",
        "company": "BioHealth Research Institute",
        "domain": "Healthcare",
        "location": "Boston, MA (Onsite/Hybrid)",
        "employment_type": "Full-time",
        "salary_range": "$85,000 - $110,000",
        "experience_required_min": 3.0,
        "experience_required_max": 6.0,
        "required_skills": [
            "Clinical Data Management", "EHR", "EMR", "HIPAA Compliance",
            "Medical Coding", "ICD-10", "Healthcare Analytics"
        ],
        "preferred_skills": [
            "Clinical Trials", "Biostatistics", "Epic Systems", "FDA Regulations", "SQL"
        ],
        "responsibilities": [
            "Oversee clinical trial data collection, validation, and discrepancy management",
            "Ensure strict adherence to HIPAA regulations, FDA guidelines, and GCP/GLP protocols",
            "Audit electronic health record (EHR) systems and maintain data integrity",
            "Perform statistical data validation and prepare regulatory clinical summaries"
        ],
        "description_text": """CLINICAL DATA SPECIALIST
Company: BioHealth Research Institute. Location: Boston, MA. Experience: 3-6 years.
Responsibilities: Lead clinical data management across phase II/III trials, ensure HIPAA compliance,
manage electronic health records (EHR/EMR), validate data completeness, and support clinical biostatistics.
Required Skills: Bachelor's or Master's in Health Informatics/Biomedical Science, Clinical Data Management,
HIPAA Compliance, Medical Coding (ICD-10), Epic Systems, and healthcare data quality management."""
    },
    {
        "job_id": "jd_full_stack_dev_04",
        "title": "Full Stack Software Engineer",
        "company": "CloudMatrix Systems",
        "domain": "Tech",
        "location": "Austin, TX (Hybrid)",
        "employment_type": "Full-time",
        "salary_range": "$110,000 - $140,000",
        "experience_required_min": 3.0,
        "experience_required_max": 6.0,
        "required_skills": [
            "Python", "TypeScript", "React", "Node.js", "PostgreSQL",
            "REST APIs", "Docker", "Git"
        ],
        "preferred_skills": [
            "GraphQL", "Redis", "AWS", "CI/CD", "Tailwind CSS"
        ],
        "responsibilities": [
            "Design and build scalable full-stack web applications and microservices",
            "Develop modern, reactive user interfaces in React and TypeScript",
            "Build robust RESTful backend APIs with Python and Node.js",
            "Manage relational databases, schema migrations, and CI/CD pipelines"
        ],
        "description_text": """FULL STACK SOFTWARE ENGINEER
Company: CloudMatrix Systems. Location: Austin, TX. Experience: 3-6 years.
We are looking for a versatile Full Stack Developer to build cloud-native applications.
Responsibilities: Implement responsive front-ends with React and TypeScript, build scalable back-end services
in Python/Node.js, write SQL queries in PostgreSQL, and maintain containerized CI/CD deployments.
Requirements: Strong proficiency in React, TypeScript, Python, REST APIs, PostgreSQL, Docker, and Git."""
    }
]


class SyntheticResumeGenerator:
    """Generates realistic synthetic candidate PDF resumes using fpdf2 for research/testing."""

    def __init__(self, output_dir: str = "./data/resumes"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_pdf(self, candidate_data: Dict[str, Any], filename: str) -> str:
        """Create a styled PDF resume file from structured candidate dictionary."""
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Header: Name and Title
        pdf.set_font("Helvetica", style="B", size=18)
        pdf.set_text_color(24, 43, 73)
        pdf.cell(0, 8, candidate_data.get("name", "Candidate Name"), new_x="LMARGIN", new_y="NEXT", align="L")

        pdf.set_font("Helvetica", style="I", size=11)
        pdf.set_text_color(80, 90, 100)
        pdf.cell(0, 6, candidate_data.get("title", "Professional"), new_x="LMARGIN", new_y="NEXT", align="L")

        # Contact Info Bar
        pdf.set_font("Helvetica", size=9)
        pdf.set_text_color(100, 100, 100)
        contact_str = f"Email: {candidate_data.get('email', '')} | Phone: {candidate_data.get('phone', '')} | Location: {candidate_data.get('location', '')}"
        pdf.cell(0, 6, contact_str, new_x="LMARGIN", new_y="NEXT", align="L")
        pdf.ln(3)

        # Section Divider Line
        pdf.set_draw_color(200, 200, 200)
        pdf.set_line_width(0.4)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(4)

        # 1. Professional Summary
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.set_text_color(24, 43, 73)
        pdf.cell(0, 6, "PROFESSIONAL SUMMARY", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=10)
        pdf.set_text_color(40, 40, 40)
        pdf.multi_cell(0, 5, candidate_data.get("summary", ""))
        pdf.ln(3)

        # 2. Technical Skills
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.set_text_color(24, 43, 73)
        pdf.cell(0, 6, "TECHNICAL SKILLS", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=9)
        pdf.set_text_color(40, 40, 40)
        skills_str = " | ".join(candidate_data.get("skills", []))
        pdf.multi_cell(0, 5, skills_str)
        pdf.ln(3)

        # 3. Professional Experience
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.set_text_color(24, 43, 73)
        pdf.cell(0, 6, "PROFESSIONAL EXPERIENCE", new_x="LMARGIN", new_y="NEXT")

        for job in candidate_data.get("experience", []):
            pdf.set_font("Helvetica", style="B", size=10)
            pdf.set_text_color(30, 30, 30)
            role_header = f"{job.get('role', '')} | {job.get('company', '')} ({job.get('dates', '')})"
            pdf.cell(0, 5, role_header, new_x="LMARGIN", new_y="NEXT")

            pdf.set_font("Helvetica", size=9)
            pdf.set_text_color(60, 60, 60)
            for bullet in job.get("bullets", []):
                pdf.multi_cell(0, 5, f"- {bullet}")
            pdf.ln(2)

        # 4. Education
        pdf.set_font("Helvetica", style="B", size=12)
        pdf.set_text_color(24, 43, 73)
        pdf.cell(0, 6, "EDUCATION", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=9)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 5, candidate_data.get("education", ""), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

        # Synthetic Disclaimer Footer
        pdf.set_font("Helvetica", style="I", size=7)
        pdf.set_text_color(150, 150, 150)
        pdf.cell(0, 8, "Synthetically generated for HireFlow AI research and testing purposes.", new_x="LMARGIN", new_y="NEXT", align="C")

        target_file = self.output_dir / filename
        pdf.output(str(target_file))
        return str(target_file)


def save_sample_job_descriptions(target_dir: Optional[str] = None) -> List[str]:
    """Persist default sample job descriptions as JSON files."""
    dest_dir = Path(target_dir or settings.SAMPLE_JDS_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    created_paths = []

    for jd in SAMPLE_JDS:
        file_path = dest_dir / f"{jd['job_id']}.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(jd, f, indent=2)
        created_paths.append(str(file_path))

    return created_paths


def ingest_existing_dataset(
    source_dir: str = "Resume_dataset",
    target_resumes_dir: Optional[str] = None,
    batch_limit: Optional[int] = None
) -> int:
    """
    Ingest pre-existing PDF resumes from Resume_dataset into data/resumes,
    parse metadata into the candidate registry, compute embeddings, and upsert to ChromaDB.
    """
    vector_store = ResumeVectorStore()
    registry = CandidateRegistry()
    gemini_client = GeminiClient()

    target_dir = Path(target_resumes_dir or settings.RESUMES_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Locate source PDF files, ignoring macOS metadata resource forks
    src_path = Path(source_dir)
    pdf_files: List[Path] = []
    if src_path.exists():
        for p in src_path.glob("**/*.pdf"):
            if not p.name.startswith("._") and "__MACOSX" not in p.parts:
                pdf_files.append(p)

    # Also include Senior_Accountant_Position.pdf if present
    extra_pdf = Path("Senior_Accountant_Position.pdf")
    if extra_pdf.exists() and extra_pdf not in pdf_files:
        pass  # JDs handled separately

    if not pdf_files:
        print(f"No PDF files located in {source_dir}.")
        return 0

    if batch_limit:
        pdf_files = pdf_files[:batch_limit]

    count_ingested = 0
    candidate_ids = []
    embeddings = []
    documents = []
    metadatas = []

    for pdf_path in pdf_files:
        try:
            # Copy file to persistent resumes storage
            dest_file = target_dir / pdf_path.name
            if not dest_file.exists():
                shutil.copy2(pdf_path, dest_file)

            # Extract text & parse metadata
            text = extract_text_from_pdf(dest_file)
            if not text.strip():
                continue

            metadata = parse_resume_text(text, file_path=str(dest_file))

            # Generate document embedding
            embedding = gemini_client.get_document_embedding(text)

            candidate_ids.append(metadata.candidate_id)
            embeddings.append(embedding)
            documents.append(text)
            metadatas.append(metadata)
            count_ingested += 1

        except Exception as e:
            print(f"Error processing {pdf_path.name}: {e}")

    # Upsert all into ChromaDB and Registry in efficient batches
    if candidate_ids:
        vector_store.upsert_batch(
            candidate_ids=candidate_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        registry.add_batch(metadatas)

    return count_ingested


def generate_additional_domain_resumes() -> int:
    """Generate supplementary synthetic resumes across Tech, Finance, and Healthcare using fpdf2."""
    generator = SyntheticResumeGenerator(settings.RESUMES_DIR)

    extra_candidates = [
        {
            "name": "Sarah Chen",
            "title": "Lead Machine Learning Engineer",
            "email": "sarah.chen@techmail.io",
            "phone": "(415) 892-1134",
            "location": "San Francisco, CA",
            "summary": "Accomplished Machine Learning Engineer with 6+ years specializing in RAG architectures, LLM fine-tuning, vector retrieval, and scalable AI microservices. Experienced in deploying enterprise AI products on AWS.",
            "skills": ["Python", "PyTorch", "LLMs", "RAG", "Vector Databases", "ChromaDB", "Docker", "FastAPI", "Kubernetes", "AWS", "CI/CD"],
            "experience": [
                {
                    "role": "Senior ML Engineer",
                    "company": "Cognitive AI Systems",
                    "dates": "2021 - Present",
                    "bullets": [
                        "Architected end-to-end RAG search pipeline using ChromaDB and Gemini embeddings, improving retrieval relevance by 42%",
                        "Built low-latency FastAPI inference microservices handling over 5 million requests daily",
                        "Fine-tuned open-source LLMs on proprietary domain data using LoRA/QLoRA techniques"
                    ]
                },
                {
                    "role": "Machine Learning Engineer",
                    "company": "DataPoint Analytics",
                    "dates": "2018 - 2021",
                    "bullets": [
                        "Developed NLP categorization models and feature extraction pipelines using PyTorch and Scikit-Learn",
                        "Maintained automated Dockerized CI/CD test suites for machine learning models"
                    ]
                }
            ],
            "education": "M.S. in Computer Science | Stanford University (2018)"
        },
        {
            "name": "Elena Rostova",
            "title": "Clinical Data Manager",
            "email": "elena.rostova@healthnet.org",
            "phone": "(617) 555-8912",
            "location": "Boston, MA",
            "summary": "Detail-oriented Clinical Data Manager with 5 years experience managing clinical trial registries, electronic health records (EHR/EMR), and ensuring full HIPAA & FDA 21 CFR Part 11 compliance.",
            "skills": ["Clinical Data Management", "EHR", "EMR", "HIPAA Compliance", "Medical Coding", "ICD-10", "Epic Systems", "Clinical Trials", "SQL"],
            "experience": [
                {
                    "role": "Lead Clinical Data Specialist",
                    "company": "MassBio Research",
                    "dates": "2021 - Present",
                    "bullets": [
                        "Managed multi-site electronic data capture (EDC) systems across Phase III oncology trials",
                        "Conducted strict HIPAA compliance audits and maintained electronic audit trails in Epic Systems",
                        "Standardized ICD-10 medical coding across patient intake datasets"
                    ]
                },
                {
                    "role": "Clinical Data Coordinator",
                    "company": "Boston Health Sciences",
                    "dates": "2019 - 2021",
                    "bullets": [
                        "Resolved data discrepancies with trial clinical coordinators and prepared regulatory reporting packages"
                    ]
                }
            ],
            "education": "B.S. in Health Informatics | Boston University (2019)"
        },
        {
            "name": "Marcus Vance",
            "title": "Senior Financial Analyst & CPA",
            "email": "marcus.vance@finpartners.com",
            "phone": "(312) 441-9082",
            "location": "Chicago, IL",
            "summary": "Certified Public Accountant (CPA) with 7 years of progressive accounting and financial analysis experience. Expert in GAAP, corporate budgeting, variance analysis, financial modeling, and QuickBooks/SAP.",
            "skills": ["Financial Reporting", "GAAP", "Tax Preparation", "Accounts Payable", "Accounts Receivable", "Variance Analysis", "Financial Modeling", "CPA", "QuickBooks", "SAP", "Excel"],
            "experience": [
                {
                    "role": "Senior Accountant / Analyst",
                    "company": "Midwest Capital Advisory",
                    "dates": "2020 - Present",
                    "bullets": [
                        "Directed month-end closing, consolidated balance sheets, and cash flow forecasting",
                        "Constructed dynamic 3-statement financial models for executive strategic planning",
                        "Led external audit defense resulting in zero material GAAP compliance deficiencies"
                    ]
                },
                {
                    "role": "Staff Accountant",
                    "company": "Grant & Thorne CPA",
                    "dates": "2017 - 2020",
                    "bullets": [
                        "Prepared corporate tax returns and handled general ledger reconciliation in QuickBooks"
                    ]
                }
            ],
            "education": "B.B.A. in Accounting | University of Illinois Urbana-Champaign (2017) | Active CPA"
        }
    ]

    count = 0
    for cand in extra_candidates:
        safe_name = cand["name"].replace(" ", "_")
        filename = f"{safe_name}_Synthetic_Resume.pdf"
        try:
            generator.generate_pdf(cand, filename)
            count += 1
        except Exception as e:
            print(f"Error generating synthetic resume for {cand['name']}: {e}")

    return count


def generate_golden_eval_dataset(output_path: Optional[str] = None) -> str:
    """Generate curated golden benchmark evaluation dataset across multiple domains."""
    target_path = Path(output_path or settings.GOLDEN_DATASET_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    golden_samples = [
        {
            "sample_id": "golden_senior_accountant_01",
            "job_id": "jd_senior_accountant_01",
            "job_title": "Senior Accountant",
            "domain": "Finance",
            "query_text": (
                "SENIOR ACCOUNTANT POSITION. We are seeking a highly skilled Senior Accountant to join our finance team. "
                "Responsibilities: Prepare and review financial statements, manage month-end and year-end closing, "
                "perform bank reconciliations, ensure GAAP compliance, prepare tax returns, and assist with financial modeling. "
                "Required Skills: Bachelor's in Accounting/Finance, 3-5 years experience, GAAP knowledge, advanced Excel, "
                "QuickBooks, tax preparation, general ledger, accounts payable and receivable."
            ),
            "expected_candidate_ids": ["cand_stephanie_young", "cand_david_sanchez", "cand_andrew_green"],
            "reference_contexts": [
                "Over 6 years of progressive accounting and financial analysis experience exceeding the 3-5 years requirement. "
                "Strong hands-on experience with month-end closing, general ledger, tax preparation, and bank reconciliations.",
                "Holds Master of Business Administration and Chartered Accountant / Enrolled Agent certifications. "
                "Demonstrated ability to drive process improvements and manage financial reporting under GAAP."
            ],
            "reference_ground_truth": (
                "Candidate Stephanie Young is a Strong Match. She holds over 6 years of progressive accounting experience "
                "in financial statement preparation, general ledger, and GAAP compliance, well exceeding the 3-5 years required. "
                "Her professional certifications and demonstrated expertise in month-end reconciliations make her an outstanding fit."
            )
        },
        {
            "sample_id": "golden_financial_analyst_02",
            "job_id": "jd_financial_analyst_02",
            "job_title": "Corporate Financial Analyst",
            "domain": "Finance",
            "query_text": (
                "Looking for a Corporate Financial Analyst with 2-4 years experience in financial modeling, variance analysis, "
                "forecasting, budgeting, and dashboard reporting in Excel and ERP systems. Must be able to support executive "
                "decision-making and cross-functional financial reviews."
            ),
            "expected_candidate_ids": ["cand_brian_carter", "cand_ashley_phillips", "cand_angela_lewis"],
            "reference_contexts": [
                "Extensive background in financial forecasting, financial modeling, variance analysis, and budget management. "
                "Proficient in advanced Excel and corporate reporting.",
                "Hands-on experience in financial statement analysis, KPI tracking, and cross-functional stakeholder reporting."
            ],
            "reference_ground_truth": (
                "Candidate Brian Carter is a Strong Match. He demonstrates dedicated expertise in financial modeling, forecasting, "
                "variance analysis, and strategic budgeting with over 4 years of experience, aligning with corporate analysis needs."
            )
        },
        {
            "sample_id": "golden_tax_specialist_03",
            "job_id": "jd_tax_specialist_03",
            "job_title": "Tax & Audit Associate",
            "domain": "Finance",
            "query_text": (
                "Seeking a Tax & Audit Associate with strong background in corporate tax returns, internal audits, cost accounting, "
                "accounts payable, accounts receivable, and compliance with statutory GAAP standards."
            ),
            "expected_candidate_ids": ["cand_brenda_rivera", "cand_thomas_martin", "cand_anthony_walker"],
            "reference_contexts": [
                "Demonstrated hands-on experience in tax preparation, cost accounting, accounts payable, and auditing procedures.",
                "Proven record in ensuring statutory tax compliance, maintaining audit trails, and executing rigorous general ledger reviews."
            ],
            "reference_ground_truth": (
                "Candidate Brenda Rivera is a Strong Match with proven background in cost accounting, tax preparation, "
                "and audit reconciliation, meeting all core compliance criteria."
            )
        },
        {
            "sample_id": "golden_risk_compliance_04",
            "job_id": "jd_risk_compliance_04",
            "job_title": "Internal Controls & Compliance Officer",
            "domain": "Finance",
            "query_text": (
                "Urgent opening for an Internal Controls & Compliance Officer to evaluate audit procedures, general ledger "
                "risk points, bank reconciliation controls, and corporate accounting governance."
            ),
            "expected_candidate_ids": ["cand_david_sanchez", "cand_matthew_mitchell", "cand_michael_clark"],
            "reference_contexts": [
                "Specialized in internal controls, general ledger review, bank reconciliation risk assessments, and compliance verification.",
                "Collaborates with leadership to strengthen financial integrity and audit preparedness across accounting operations."
            ],
            "reference_ground_truth": (
                "Candidate David Sanchez offers extensive experience in financial controls, auditing, and ledger verification, "
                "providing reliable oversight for governance and risk mitigation."
            )
        },
        {
            "sample_id": "golden_ml_engineer_05",
            "job_id": "jd_ml_engineer_02",
            "job_title": "Senior Machine Learning Engineer",
            "domain": "Tech",
            "query_text": (
                "Apex Neural Labs is hiring a Senior ML Engineer with 4-8 years experience in Python, PyTorch, LLMs, RAG, "
                "Vector Databases (ChromaDB), Docker, FastAPI, and scalable machine learning microservices."
            ),
            "expected_candidate_ids": ["cand_alex_chen", "cand_sarah_jenkins"],
            "reference_contexts": [
                "Senior Machine Learning Engineer with 6+ years experience building retrieval-augmented generation (RAG) systems, "
                "vector database indexing, PyTorch deep learning pipelines, and deploying containerized FastAPI microservices.",
                "Deep expertise in transformer models, vector similarity search, embeddings optimization, and high-throughput production ML deployment."
            ],
            "reference_ground_truth": (
                "Candidate Alex Chen is a Strong Match with 6+ years specializing in RAG architectures, PyTorch, vector databases, "
                "and production microservice deployment in Python and Docker."
            )
        },
        {
            "sample_id": "golden_clinical_analyst_06",
            "job_id": "jd_clinical_analyst_03",
            "job_title": "Clinical Healthcare Data Analyst",
            "domain": "Healthcare",
            "query_text": (
                "Seeking a Clinical Healthcare Data Analyst with 3-6 years experience analyzing electronic health records (EHR/EMR), "
                "patient outcome metrics, HIPAA compliance, healthcare informatics, and SQL/Python medical data reporting."
            ),
            "expected_candidate_ids": ["cand_dr_elena_rostova"],
            "reference_contexts": [
                "Over 5 years of healthcare informatics and clinical data analysis experience across hospital systems. "
                "Expert in EHR/EMR patient analytics, HIPAA regulatory standards, and clinical quality metric reporting.",
                "Strong proficiency in SQL, healthcare outcome modeling, clinical trial data tracking, and hospital workflow optimization."
            ],
            "reference_ground_truth": (
                "Candidate Dr. Elena Rostova is a Strong Match, possessing over 5 years of dedicated clinical informatics and "
                "EHR data experience with strict adherence to HIPAA standards and clinical analytics."
            )
        }
    ]

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(golden_samples, f, indent=2)

    return str(target_path)


def seed_all() -> Dict[str, Any]:
    """Execute complete initial seeding: Sample JDs, synthetic generation, and batch dataset ingestion."""
    # 1. Save sample JDs
    jd_paths = save_sample_job_descriptions()

    # 2. Generate extra multi-domain synthetic resumes via fpdf2 into data/resumes
    extra_count = generate_additional_domain_resumes()

    # 3. Copy pre-existing Resume_dataset PDFs into data/resumes if not already present
    target_dir = Path(settings.RESUMES_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    src_path = Path("Resume_dataset")
    if src_path.exists():
        for p in src_path.glob("**/*.pdf"):
            if not p.name.startswith("._") and "__MACOSX" not in p.parts:
                dest = target_dir / p.name
                if not dest.exists():
                    shutil.copy2(p, dest)

    # 4. Ingest data/resumes in a single pass
    ingested_count = ingest_existing_dataset(source_dir=settings.RESUMES_DIR)

    # 5. Generate golden evaluation benchmark dataset
    golden_path = generate_golden_eval_dataset()

    total_in_db = ResumeVectorStore().count()
    return {
        "jds_created": len(jd_paths),
        "synthetic_resumes_generated": extra_count,
        "total_resumes_indexed": total_in_db,
        "golden_eval_dataset": golden_path
    }


if __name__ == "__main__":
    print("Executing HireFlow AI Seed Data Pipeline...")
    results = seed_all()
    print("Seed Complete:", results)
