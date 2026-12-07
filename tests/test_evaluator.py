import os
import pytest
from pathlib import Path

from src.schemas import (
    OfflineEvalSample,
    OfflineEvalResult,
    OnlineEvalResult,
    EvalBenchmarkReport,
    CandidateMetadata,
    CandidateMatchResult,
    MatchMetrics
)
from src.evaluator import (
    HireFlowEvaluator,
    GeminiRagasLLM,
    GeminiRagasEmbeddings
)
from src.gemini_client import GeminiClient


@pytest.fixture
def evaluator(tmp_path):
    """Fixture providing an isolated HireFlowEvaluator instance with temp storage."""
    golden_path = tmp_path / "test_golden.json"
    history_path = tmp_path / "test_history.csv"
    online_path = tmp_path / "test_online.csv"

    eval_instance = HireFlowEvaluator(
        golden_dataset_path=str(golden_path),
        offline_history_path=str(history_path),
        online_logs_path=str(online_path)
    )
    return eval_instance


def test_ragas_schemas():
    """Verify RAGAS Pydantic schema validation and metric bounds."""
    sample = OfflineEvalSample(
        sample_id="test_01",
        job_id="job_01",
        job_title="Software Engineer",
        domain="Tech",
        query_text="Looking for a Python backend engineer with FastAPI and PostgreSQL.",
        expected_candidate_ids=["cand_01", "cand_02"],
        reference_contexts=["5 years experience in Python and FastAPI."],
        reference_ground_truth="Candidate is a strong match."
    )
    assert sample.sample_id == "test_01"
    assert len(sample.expected_candidate_ids) == 2

    result = OfflineEvalResult(
        sample_id="test_01",
        job_title="Software Engineer",
        domain="Tech",
        retrieved_candidate_ids=["cand_01"],
        context_precision=0.90,
        context_recall=0.80,
        faithfulness=0.95,
        answer_relevancy=0.88,
        ragas_score=0.882,
        latency_ms=150.0
    )
    assert 0.0 <= result.context_precision <= 1.0
    assert 0.0 <= result.faithfulness <= 1.0
    assert result.ragas_score == 0.882

    online = OnlineEvalResult(
        eval_id="eval_test_01",
        timestamp="2026-11-29 12:00:00",
        query_title="Backend Engineer",
        candidate_id="cand_01",
        candidate_name="Alice Smith",
        faithfulness=0.92,
        answer_relevancy=0.89,
        quality_label="High Quality",
        latency_ms=45.2
    )
    assert online.quality_label == "High Quality"
    assert online.recruiter_rating is None


def test_golden_dataset_loading(evaluator):
    """Verify loading and structure of curated golden benchmark dataset."""
    samples = evaluator.load_golden_dataset()
    assert len(samples) >= 4

    for s in samples:
        assert s.sample_id.startswith("golden_")
        assert len(s.query_text) > 20
        assert len(s.expected_candidate_ids) > 0
        assert len(s.reference_contexts) > 0
        assert len(s.reference_ground_truth) > 10


def test_gemini_ragas_adapters():
    """Verify custom Gemini adapters for Ragas."""
    client = GeminiClient()
    ragas_llm = GeminiRagasLLM(gemini_client=client)
    ragas_emb = GeminiRagasEmbeddings(gemini_client=client)

    # Test embeddings adapter
    query_vec = ragas_emb.embed_query("Python developer")
    assert isinstance(query_vec, list)
    assert len(query_vec) == 768

    doc_vecs = ragas_emb.embed_documents(["Resume text snippet"])
    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) == 768


def test_offline_benchmark_execution(evaluator):
    """Verify execution of offline benchmark and persistence of historical reports."""
    # Test on a 1-sample slice for fast deterministic execution
    sample_slice = evaluator.load_golden_dataset()[:1]
    report = evaluator.evaluate_offline_benchmark(
        samples=sample_slice,
        top_k=3,
        notes="Automated pytest benchmark"
    )

    assert isinstance(report, EvalBenchmarkReport)
    assert report.total_samples == 1
    assert 0.0 <= report.avg_context_precision <= 1.0
    assert 0.0 <= report.avg_context_recall <= 1.0
    assert 0.0 <= report.avg_faithfulness <= 1.0
    assert 0.0 <= report.avg_answer_relevancy <= 1.0
    assert 0.0 <= report.overall_ragas_score <= 1.0

    # Verify CSV persistence
    history_df = evaluator.get_offline_history()
    assert not history_df.empty
    assert report.run_id in history_df["run_id"].values


def test_online_telemetry_evaluation_and_feedback(evaluator):
    """Verify live search telemetry computation and recruiter feedback recording."""
    sample_meta = CandidateMetadata(
        candidate_id="cand_test_01",
        name="John Doe",
        email="john@example.com",
        phone="555-0100",
        location="New York, NY",
        years_of_experience=5.0,
        experience_level="Senior",
        domain="Finance",
        skills=["GAAP", "Financial Reporting", "Excel", "QuickBooks"]
    )
    sample_metrics = MatchMetrics(
        semantic_similarity=0.82,
        skills_match_score=0.75,
        experience_match_score=1.0,
        composite_score=85.0,
        matched_skills=["GAAP", "Financial Reporting"],
        missing_skills=["Tax Preparation"]
    )
    match_res = CandidateMatchResult(
        candidate_id="cand_test_01",
        metadata=sample_meta,
        metrics=sample_metrics
    )

    # 1. Evaluate online telemetry
    online_res = evaluator.evaluate_online_telemetry(
        query_title="Senior Accountant Role",
        query_text="Need GAAP, Financial Reporting, and QuickBooks.",
        candidate_result=match_res,
        resume_text="Senior Accountant with 5 years experience in GAAP and financial reporting."
    )

    assert isinstance(online_res, OnlineEvalResult)
    assert 0.0 <= online_res.faithfulness <= 1.0
    assert 0.0 <= online_res.answer_relevancy <= 1.0
    assert online_res.quality_label in ["High Quality", "Good Fit", "Borderline", "Low Quality"]

    # 2. Verify online logs CSV
    logs_df = evaluator.get_online_telemetry_logs()
    assert not logs_df.empty
    assert online_res.eval_id in logs_df["eval_id"].values

    # 3. Log recruiter feedback
    success = evaluator.log_recruiter_feedback(
        eval_id=online_res.eval_id,
        rating=5,
        feedback="Verified outstanding match"
    )
    assert success is True

    # 4. Verify feedback persisted
    updated_logs = evaluator.get_online_telemetry_logs()
    matched_row = updated_logs[updated_logs["eval_id"] == online_res.eval_id].iloc[0]
    assert int(matched_row["recruiter_rating"]) == 5
    assert matched_row["recruiter_feedback"] == "Verified outstanding match"
