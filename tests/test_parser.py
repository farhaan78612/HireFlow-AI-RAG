import os
import pytest
from pathlib import Path

from src.schemas import CandidateMetadata
from src.parser import extract_text_from_pdf, parse_resume_text, CandidateRegistry, DOMAIN_SKILLS


def test_domain_skills_presence():
    """Verify predefined skill sets exist for all target domains."""
    assert "Finance" in DOMAIN_SKILLS
    assert "Tech" in DOMAIN_SKILLS
    assert "Healthcare" in DOMAIN_SKILLS
    assert len(DOMAIN_SKILLS["Finance"]) > 10
    assert len(DOMAIN_SKILLS["Tech"]) > 10


def test_parse_synthetic_resume_text():
    """Test text parsing heuristic extraction on a structured resume string."""
    sample_text = """
    JANE DOE
    Senior Software Engineer
    Email: jane.doe@example.com
    Phone: (555) 123-4567
    Location: Seattle, WA

    PROFESSIONAL SUMMARY
    Passionate software engineer with 6 years of experience building scalable systems in Python and Docker.

    TECHNICAL SKILLS
    Python, FastAPI, Docker, Kubernetes, PostgreSQL, Git, LLMs, ChromaDB

    PROFESSIONAL EXPERIENCE
    Senior Developer | Acme Corp (2020 - Present)
    - Built microservices and vector search pipelines.

    Software Engineer | Beta LLC (2018 - 2020)
    - Developed REST APIs and database models.

    EDUCATION
    B.S. in Computer Science | University of Washington (2018)
    """
    metadata = parse_resume_text(sample_text, file_path="Jane_Doe_Resume.pdf")

    assert metadata.name == "Jane Doe"
    assert metadata.email == "jane.doe@example.com"
    assert "Seattle" in metadata.location
    assert metadata.years_of_experience >= 5.0
    assert metadata.domain == "Tech"
    assert "Python" in metadata.skills
    assert "Docker" in metadata.skills


def test_candidate_registry_lifecycle(tmp_path):
    """Test adding, querying, filtering, and saving candidates in CandidateRegistry."""
    test_csv = tmp_path / "test_registry.csv"
    registry = CandidateRegistry(csv_path=str(test_csv))

    cand1 = CandidateMetadata(
        candidate_id="cand_test_01",
        name="Alice Smith",
        email="alice@tech.org",
        phone="555-0100",
        location="New York, NY",
        years_of_experience=4.5,
        experience_level="Mid",
        domain="Tech",
        skills=["Python", "FastAPI", "Docker"],
        education="B.S. CS"
    )

    cand2 = CandidateMetadata(
        candidate_id="cand_test_02",
        name="Bob Jones",
        email="bob@finance.org",
        phone="555-0200",
        location="Chicago, IL",
        years_of_experience=8.0,
        experience_level="Senior",
        domain="Finance",
        skills=["Financial Reporting", "GAAP", "QuickBooks"],
        education="B.S. Accounting"
    )

    registry.add_or_update(cand1)
    registry.add_or_update(cand2)

    # Check persistence
    assert test_csv.exists()

    # Reload registry
    reloaded = CandidateRegistry(csv_path=str(test_csv))
    assert len(reloaded.df) == 2

    retrieved = reloaded.get_candidate("cand_test_01")
    assert retrieved is not None
    assert retrieved.name == "Alice Smith"

    # Test filtering by domain
    tech_candidates = reloaded.filter_candidates(domain="Tech")
    assert len(tech_candidates) == 1
    assert tech_candidates.iloc[0]["candidate_id"] == "cand_test_01"

    # Test filtering by experience
    senior_candidates = reloaded.filter_candidates(min_experience=6.0)
    assert len(senior_candidates) == 1
    assert senior_candidates.iloc[0]["candidate_id"] == "cand_test_02"

    # Summary statistics
    stats = reloaded.summary_statistics()
    assert stats["total_candidates"] == 2
    assert "Tech" in stats["domain_distribution"]
    assert "Finance" in stats["domain_distribution"]
