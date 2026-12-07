import pytest
from src.schemas import PriorityWeights, CandidateMetadata, JobDescriptionSchema
from src.matcher import HireFlowMatcher


def test_priority_weights_normalization():
    """Verify PriorityWeights model_validator normalizes weights to sum to 1.0."""
    weights = PriorityWeights(
        semantic_weight=0.5,
        skills_weight=0.5,
        experience_weight=0.5
    )
    total = weights.semantic_weight + weights.skills_weight + weights.experience_weight
    assert abs(total - 1.0) < 0.01


def test_skills_overlap_calculation():
    """Verify skills overlap scoring logic."""
    matcher = HireFlowMatcher()

    candidate_skills = ["Python", "FastAPI", "Docker", "PostgreSQL"]
    jd_required_skills = ["Python", "Docker", "Kubernetes", "AWS"]

    score, matched, missing = matcher.calculate_skills_overlap(
        candidate_skills, jd_required_skills
    )

    assert score == 0.5  # 2 of 4 matched
    assert "Python" in matched
    assert "Docker" in matched
    assert "Kubernetes" in missing
    assert "AWS" in missing


def test_experience_scoring():
    """Verify experience scoring handles meeting, exceeding, and falling short."""
    matcher = HireFlowMatcher()

    # Exact match or exceeds required min
    assert matcher.calculate_experience_score(candidate_exp=5.0, min_required_exp=3.0) == 1.0

    # Falls short of required min
    score_junior = matcher.calculate_experience_score(candidate_exp=1.0, min_required_exp=4.0)
    assert score_junior < 1.0
    assert score_junior > 0.0


def test_interpretability_metrics():
    """Verify interpretability metrics calculation."""
    matcher = HireFlowMatcher()

    metrics = matcher.compute_interpretability_metrics([])
    assert metrics["candidate_count"] == 0
    assert metrics["mean_composite_score"] == 0.0
