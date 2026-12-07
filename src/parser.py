import os
import re
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
import pandas as pd
import pypdf

from src.config import settings
from src.schemas import CandidateMetadata


# Common domain skills dictionary for robust skill extraction
DOMAIN_SKILLS = {
    "Finance": [
        "Financial Reporting", "Tax Preparation", "Fixed Asset Management", "Payroll Processing",
        "Accounts Payable", "Accounts Receivable", "Year-End Closing", "Bank Reconciliation",
        "Variance Analysis", "Financial Modeling", "Forecasting", "Internal Audits", "GAAP",
        "Budgeting", "QuickBooks", "SAP", "Oracle", "Sage", "NetSuite", "Excel", "SQL",
        "CPA", "General Ledger", "Balance Sheet", "Cash Flow", "SEC Reporting", "Cost Accounting"
    ],
    "Tech": [
        "Python", "JavaScript", "TypeScript", "React", "Node.js", "Docker", "Kubernetes",
        "AWS", "GCP", "Azure", "PostgreSQL", "MongoDB", "Redis", "REST APIs", "GraphQL",
        "CI/CD", "Git", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch",
        "NLP", "Vector Databases", "ChromaDB", "LLMs", "RAG", "Data Pipelines", "FastAPI"
    ],
    "Healthcare": [
        "Clinical Data Management", "EHR", "EMR", "HIPAA Compliance", "Medical Coding",
        "ICD-10", "Health Informatics", "Clinical Trials", "Biostatistics", "Patient Care",
        "Epic Systems", "Cerner", "Healthcare Analytics", "FDA Regulations", "GCP/GLP"
    ]
}


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """Extract clean, normalized text from a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    text_parts = []
    try:
        reader = pypdf.PdfReader(str(path))
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text_parts.append(extracted)
    except Exception as e:
        raise ValueError(f"Failed to extract text from {path.name}: {e}")

    full_text = "\n".join(text_parts)
    # Clean up whitespace while preserving paragraphs
    cleaned = re.sub(r'\r\n', '\n', full_text)
    cleaned = re.sub(r'[ \t]+', ' ', cleaned)
    return cleaned.strip()


def parse_resume_text(text: str, file_path: str = "") -> CandidateMetadata:
    """Parse raw resume text into structured CandidateMetadata using robust heuristics."""
    file_name = Path(file_path).name if file_path else ""
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    # 1. Candidate Name
    name = ""
    # Try parsing name from standard synthetic filename: First_Last_Resume_XX.pdf
    if file_name and "_" in file_name:
        match = re.match(r"^([A-Za-z]+)_([A-Za-z]+)_Resume", file_name)
        if match:
            name = f"{match.group(1)} {match.group(2)}"

    # If name not in filename, look at top lines
    if not name and lines:
        for line in lines[:3]:
            # Look for lines that look like a person's name (2-3 words, no symbols)
            if re.match(r'^[A-Z][a-zA-Z\.\'\-]+\s+[A-Z][a-zA-Z\.\'\-]+(?:\s+[A-Z][a-zA-Z\.\'\-]+)?$', line):
                name = line.strip()
                break
        if not name:
            name = lines[0] if lines else "Unknown Candidate"

    # 2. Email Address
    email_match = re.search(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+', text)
    email = email_match.group(0).lower() if email_match else ""

    # Candidate ID
    safe_name_id = re.sub(r'[^a-zA-Z0-9]', '_', name.lower())
    candidate_id = f"cand_{safe_name_id}" if safe_name_id else f"cand_{hash(text) % 1000000}"

    # 3. Phone Number
    phone_match = re.search(r'(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', text)
    phone = phone_match.group(0) if phone_match else ""

    # 4. Location
    loc_match = re.search(r'Location:\s*([^\n\r,]+(?:,\s*[A-Z]{2})?)', text, re.IGNORECASE)
    if loc_match:
        location = loc_match.group(1).strip()
    else:
        # Secondary pattern: City, State
        city_state_match = re.search(r'\b([A-Z][a-zA-Z\s]{2,20}),\s*([A-Z]{2})\b', text)
        location = f"{city_state_match.group(1)}, {city_state_match.group(2)}" if city_state_match else ""

    # 5. Extract Skills
    found_skills: set[str] = set()

    # Match skills from explicit sections
    sections_pattern = re.compile(
        r'(?:TECHNICAL SKILLS|SOFTWARE PROFICIENCY|SKILLS|CORE COMPETENCIES|AREAS OF EXPERTISE)[\s:]*\n(.*?)(?=\n[A-Z\s]{4,}|\Z)',
        re.DOTALL | re.IGNORECASE
    )
    for section_match in sections_pattern.finditer(text):
        section_body = section_match.group(1)
        # Split by bullet points, newlines, commas, pipes
        items = re.split(r'[\n,•|–;]+', section_body)
        for item in items:
            item_clean = item.strip()
            if item_clean and len(item_clean) < 40 and not any(k in item_clean.lower() for k in ["experience", "education", "summary", "project"]):
                found_skills.add(item_clean)

    # Cross-reference with dictionary of domain skills
    for domain, skills_list in DOMAIN_SKILLS.items():
        for skill in skills_list:
            if re.search(r'\b' + re.escape(skill) + r'\b', text, re.IGNORECASE):
                found_skills.add(skill)

    # 6. Education
    education = ""
    edu_match = re.search(
        r'(?:EDUCATION|ACADEMIC BACKGROUND)[\s:]*\n(.*?)(?=\n[A-Z\s]{4,}|\Z)',
        text,
        re.DOTALL | re.IGNORECASE
    )
    if edu_match:
        edu_lines = [l.strip() for l in edu_match.group(1).splitlines() if l.strip()]
        education = " | ".join(edu_lines[:3])
    else:
        # Fallback to degree mentions
        degree_match = re.search(r'(Bachelor|Master|B\.S\.|M\.S\.|B\.A\.|MBA|Ph\.D\.)[^,\n\r]+', text, re.IGNORECASE)
        education = degree_match.group(0).strip() if degree_match else "Degree Not Specified"

    # 7. Professional Summary
    summary = ""
    summary_match = re.search(
        r'(?:PROFESSIONAL SUMMARY|EXECUTIVE SUMMARY|SUMMARY|PROFILE)[\s:]*\n(.*?)(?=\n[A-Z\s]{4,}|\Z)',
        text,
        re.DOTALL | re.IGNORECASE
    )
    if summary_match:
        summary_lines = [l.strip() for l in summary_match.group(1).splitlines() if l.strip()]
        summary = " ".join(summary_lines[:4])

    # 8. Experience Calculation & Domain Detection
    years_of_experience = 0.0

    # Look for explicit mentions like "5+ years of experience"
    exp_text_match = re.search(r'(\d+)\+?\s*years(?:\s+of)?\s+experience', text, re.IGNORECASE)
    if exp_text_match:
        years_of_experience = float(exp_text_match.group(1))
    else:
        # Detect year ranges like 2018 - 2023, 2021 - Present
        year_ranges = re.findall(r'\b(20\d{2}|19\d{2})\s*[-–—to]+\s*(Present|Current|20\d{2})\b', text, re.IGNORECASE)
        total_months = 0
        current_year = 2026
        for start_str, end_str in year_ranges:
            try:
                start_yr = int(start_str)
                end_yr = current_year if end_str.lower() in ["present", "current"] else int(end_str)
                duration = max(0, end_yr - start_yr)
                total_months += duration * 12
            except ValueError:
                pass

        if total_months > 0:
            years_of_experience = round(total_months / 12.0, 1)

    # Fallback heuristic based on intern or graduate titles
    if years_of_experience == 0.0:
        if re.search(r'\b(recent graduate|intern|internship|entry level)\b', text, re.IGNORECASE):
            years_of_experience = 1.0
        elif re.search(r'\b(senior|lead|principal|director|manager)\b', text, re.IGNORECASE):
            years_of_experience = 6.0
        else:
            years_of_experience = 3.0

    # Determine Experience Level
    if years_of_experience < 2.0:
        experience_level = "Entry"
    elif years_of_experience < 5.0:
        experience_level = "Mid"
    elif years_of_experience < 9.0:
        experience_level = "Senior"
    elif years_of_experience < 15.0:
        experience_level = "Lead"
    else:
        experience_level = "Executive"

    # 9. Domain Identification
    domain_scores = {
        "Finance": sum(1 for s in found_skills if s in DOMAIN_SKILLS["Finance"]),
        "Tech": sum(1 for s in found_skills if s in DOMAIN_SKILLS["Tech"]),
        "Healthcare": sum(1 for s in found_skills if s in DOMAIN_SKILLS["Healthcare"])
    }
    # Check general text keywords
    if re.search(r'\b(accountant|accounting|cpa|audit|financial|tax)\b', text, re.IGNORECASE):
        domain_scores["Finance"] += 3
    if re.search(r'\b(developer|software|engineer|cloud|python|full stack)\b', text, re.IGNORECASE):
        domain_scores["Tech"] += 3
    if re.search(r'\b(clinical|patient|healthcare|medical|hospital|informatics)\b', text, re.IGNORECASE):
        domain_scores["Healthcare"] += 3

    best_domain = max(domain_scores, key=domain_scores.get)
    assigned_domain = best_domain if domain_scores[best_domain] > 0 else "General"

    return CandidateMetadata(
        candidate_id=candidate_id,
        name=name,
        email=email,
        phone=phone,
        location=location,
        years_of_experience=years_of_experience,
        experience_level=experience_level,
        domain=assigned_domain,
        skills=sorted(list(found_skills)),
        education=education,
        summary=summary,
        file_name=file_name,
        file_path=str(file_path) if file_path else ""
    )


class CandidateRegistry:
    """Manages tabular candidate metadata storage and filtering via Pandas."""

    COLUMNS = [
        "candidate_id", "name", "email", "phone", "location",
        "years_of_experience", "experience_level", "domain",
        "skills", "education", "summary", "file_name", "file_path"
    ]

    def __init__(self, csv_path: Optional[str] = None):
        self.csv_path = Path(csv_path or settings.REGISTRY_CSV_PATH)
        self.df: pd.DataFrame = self._load()

    def _load(self) -> pd.DataFrame:
        """Load registry from CSV or return empty DataFrame with defined columns."""
        if self.csv_path.exists():
            try:
                df = pd.read_csv(self.csv_path).fillna("")
                # Ensure all columns exist
                for col in self.COLUMNS:
                    if col not in df.columns:
                        df[col] = ""
                # Parse skills column back to list
                if "skills" in df.columns:
                    df["skills"] = df["skills"].apply(
                        lambda x: [s.strip() for s in str(x).split(",")] if pd.notna(x) and str(x).strip() else []
                    )
                return df
            except Exception as e:
                print(f"Warning: Failed to load registry CSV: {e}")

        # Empty DataFrame
        return pd.DataFrame(columns=self.COLUMNS)

    def save(self) -> None:
        """Persist registry DataFrame to CSV on disk."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        save_df = self.df.copy()
        # Flatten skills list to comma-separated string for CSV
        if "skills" in save_df.columns:
            save_df["skills"] = save_df["skills"].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else str(x)
            )
        save_df.to_csv(self.csv_path, index=False)

    def add_or_update(self, metadata: CandidateMetadata, save_immediately: bool = True) -> None:
        """Insert or update a candidate record in the registry."""
        data_dict = metadata.model_dump()
        row_dict = {k: data_dict.get(k, "") for k in self.COLUMNS}

        if not self.df.empty and metadata.candidate_id in self.df["candidate_id"].values:
            idx = self.df[self.df["candidate_id"] == metadata.candidate_id].index[0]
            for col, val in row_dict.items():
                self.df.at[idx, col] = val
        else:
            new_row = pd.DataFrame([row_dict])
            self.df = pd.concat([self.df, new_row], ignore_index=True)

        if save_immediately:
            self.save()

    def add_batch(self, metadatas: List[CandidateMetadata]) -> None:
        """Insert or update multiple candidate records efficiently in one batch."""
        if not metadatas:
            return

        rows = []
        for m in metadatas:
            data_dict = m.model_dump()
            rows.append({k: data_dict.get(k, "") for k in self.COLUMNS})

        new_df = pd.DataFrame(rows)
        if self.df.empty:
            self.df = new_df
        else:
            # Drop duplicates by candidate_id, keeping the newest
            self.df = pd.concat([self.df, new_df], ignore_index=True).drop_duplicates(
                subset=["candidate_id"], keep="last"
            )

        self.save()

    def get_candidate(self, candidate_id: str) -> Optional[CandidateMetadata]:
        """Fetch a candidate by ID."""
        if self.df.empty:
            return None
        matches = self.df[self.df["candidate_id"] == candidate_id]
        if matches.empty:
            return None
        raw_record = matches.iloc[0].to_dict()
        record = {}
        for k, v in raw_record.items():
            if isinstance(v, list):
                record[k] = v
            elif isinstance(v, float) and pd.isna(v):
                record[k] = ""
            elif v is None:
                record[k] = ""
            else:
                record[k] = v
        if isinstance(record.get("skills"), str):
            record["skills"] = [s.strip() for s in record["skills"].split(",") if s.strip()]
        if not isinstance(record.get("skills"), list):
            record["skills"] = []
        return CandidateMetadata(**record)

    def filter_candidates(
        self,
        domain: Optional[str] = None,
        min_experience: float = 0.0,
        max_experience: Optional[float] = None,
        required_skills: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Filter candidate registry by domain, experience range, and required skills."""
        if self.df.empty:
            return self.df

        filtered = self.df.copy()

        if domain and domain != "All":
            filtered = filtered[filtered["domain"] == domain]

        if min_experience > 0:
            filtered = filtered[filtered["years_of_experience"] >= min_experience]

        if max_experience is not None:
            filtered = filtered[filtered["years_of_experience"] <= max_experience]

        if required_skills:
            req_set = {s.lower() for s in required_skills}

            def has_any_skill(candidate_skills):
                if not isinstance(candidate_skills, list):
                    return False
                return bool(set(s.lower() for s in candidate_skills) & req_set)

            filtered = filtered[filtered["skills"].apply(has_any_skill)]

        return filtered

    def summary_statistics(self) -> Dict[str, Any]:
        """Return registry aggregate stats for dashboard metrics."""
        total = len(self.df)
        if total == 0:
            return {
                "total_candidates": 0,
                "domain_distribution": {},
                "avg_experience": 0.0,
                "top_skills": []
            }

        domain_counts = self.df["domain"].value_counts().to_dict()
        avg_exp = round(float(self.df["years_of_experience"].mean()), 1)

        # Collect top skills
        all_skills = []
        for s_list in self.df["skills"]:
            if isinstance(s_list, list):
                all_skills.extend(s_list)
        skill_counts = pd.Series(all_skills).value_counts().head(10).to_dict()

        return {
            "total_candidates": total,
            "domain_distribution": domain_counts,
            "avg_experience": avg_exp,
            "top_skills": skill_counts
        }
