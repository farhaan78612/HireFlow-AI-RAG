import re
from typing import List, Optional, Dict, Any, Union
import numpy as np

from src.schemas import (
    PriorityWeights,
    CandidateMetadata,
    CandidateEvaluation,
    JobDescriptionSchema,
    MatchMetrics,
    CandidateMatchResult
)
from src.vector_store import ResumeVectorStore
from src.parser import CandidateRegistry, DOMAIN_SKILLS
from src.gemini_client import GeminiClient


class HireFlowMatcher:
    """End-to-end RAG matching pipeline with dynamic priority weighting and Gemini evaluations."""

    def __init__(
        self,
        vector_store: Optional[ResumeVectorStore] = None,
        registry: Optional[CandidateRegistry] = None,
        gemini_client: Optional[GeminiClient] = None
    ):
        self.vector_store = vector_store or ResumeVectorStore()
        self.registry = registry or CandidateRegistry()
        self.gemini_client = gemini_client or GeminiClient()

    def extract_jd_skills(self, jd_text: str) -> List[str]:
        """Extract skills mentioned in job description text."""
        extracted: set[str] = set()
        for domain, skills in DOMAIN_SKILLS.items():
            for skill in skills:
                if re.search(r'\b' + re.escape(skill) + r'\b', jd_text, re.IGNORECASE):
                    extracted.add(skill)
        return sorted(list(extracted))

    def calculate_skills_overlap(
        self,
        candidate_skills: List[str],
        jd_required_skills: List[str]
    ) -> tuple[float, List[str], List[str]]:
        """Calculate skill overlap ratio, matched skills, and missing skills."""
        if not jd_required_skills:
            return 1.0, candidate_skills[:5], []

        cand_set = {s.lower() for s in candidate_skills}
        matched = []
        missing = []

        for req in jd_required_skills:
            req_lower = req.lower()
            if any(req_lower in s or s in req_lower for s in cand_set):
                matched.append(req)
            else:
                missing.append(req)

        overlap_score = len(matched) / len(jd_required_skills)
        return round(overlap_score, 3), matched, missing

    def calculate_experience_score(
        self,
        candidate_exp: float,
        min_required_exp: float,
        max_required_exp: float = 15.0
    ) -> float:
        """Score candidate experience against JD required minimum and ideal range."""
        if min_required_exp <= 0.0:
            return 1.0

        if candidate_exp >= min_required_exp:
            # Full score if within range, slight decay if overqualified by > 8 years
            if candidate_exp > (max_required_exp + 5):
                return 0.85
            return 1.0
        else:
            # Partial credit for near experience
            ratio = candidate_exp / min_required_exp
            return round(max(0.1, ratio ** 1.2), 3)

    def match_candidates(
        self,
        job_description: Union[JobDescriptionSchema, str],
        priority_weights: Optional[PriorityWeights] = None,
        top_k: int = 5,
        domain_filter: Optional[str] = None,
        min_experience_filter: float = 0.0,
        evaluate_llm_top_n: int = 3
    ) -> List[CandidateMatchResult]:
        """Execute the complete multi-stage RAG candidate matching and evaluation pipeline."""
        weights = priority_weights or PriorityWeights()

        # 1. Parse Job Description Text and Skills
        if isinstance(job_description, JobDescriptionSchema):
            jd_text = job_description.description_text or f"{job_description.title} {job_description.company}"
            jd_skills = job_description.required_skills or self.extract_jd_skills(jd_text)
            min_exp = job_description.experience_required_min
            max_exp = job_description.experience_required_max
        else:
            jd_text = str(job_description)
            jd_skills = self.extract_jd_skills(jd_text)
            min_exp = min_experience_filter
            max_exp = 15.0

        total_indexed = self.vector_store.count()
        if total_indexed == 0:
            return []

        # 2. Generate Query Embedding
        query_embedding = self.gemini_client.get_query_embedding(jd_text)

        # 3. Retrieve Candidates from Vector Store
        # Retrieve more candidates (e.g. up to 25) to allow post-filtering and re-ranking
        fetch_k = min(total_indexed, max(top_k * 4, 15))
        where_clause = None
        if domain_filter and domain_filter != "All":
            where_clause = {"domain": domain_filter}

        vector_results = self.vector_store.query(
            query_embedding=query_embedding,
            top_k=fetch_k,
            where=where_clause
        )

        candidate_ids = vector_results["ids"][0] if vector_results.get("ids") else []
        distances = vector_results["distances"][0] if vector_results.get("distances") else []
        documents = vector_results["documents"][0] if vector_results.get("documents") else []
        metadatas = vector_results["metadatas"][0] if vector_results.get("metadatas") else []

        ranked_results: List[CandidateMatchResult] = []

        for cand_id, dist, doc, raw_meta in zip(candidate_ids, distances, documents, metadatas):
            # Fetch structured metadata from registry if available, else reconstructed from ChromaDB
            meta_obj = self.registry.get_candidate(cand_id)
            if not meta_obj:
                skills_list = [s.strip() for s in str(raw_meta.get("skills", "")).split(",") if s.strip()]
                meta_obj = CandidateMetadata(
                    candidate_id=cand_id,
                    name=str(raw_meta.get("name", "Unknown")),
                    email=str(raw_meta.get("email", "")),
                    phone=str(raw_meta.get("phone", "")),
                    location=str(raw_meta.get("location", "")),
                    years_of_experience=float(raw_meta.get("years_of_experience", 0.0)),
                    experience_level=raw_meta.get("experience_level", "Mid"),
                    domain=raw_meta.get("domain", "General"),
                    skills=skills_list,
                    education=str(raw_meta.get("education", "")),
                    summary=str(raw_meta.get("summary", "")),
                    file_name=str(raw_meta.get("file_name", ""))
                )

            # Apply hard minimum experience filter if specified
            if min_experience_filter > 0.0 and meta_obj.years_of_experience < min_experience_filter:
                continue

            # 4. Compute Component Scores
            # Cosine similarity: S_semantic = max(0, 1 - distance)
            semantic_sim = max(0.0, min(1.0, 1.0 - float(dist)))

            # Skills overlap score
            skills_score, matched_skills, missing_skills = self.calculate_skills_overlap(
                meta_obj.skills, jd_skills
            )

            # Experience alignment score
            exp_score = self.calculate_experience_score(
                meta_obj.years_of_experience, min_exp, max_exp
            )

            # Composite weighted score (0.0 to 100.0)
            composite = 100.0 * (
                (weights.semantic_weight * semantic_sim) +
                (weights.skills_weight * skills_score) +
                (weights.experience_weight * exp_score)
            )
            composite = round(min(100.0, max(0.0, composite)), 1)

            metrics = MatchMetrics(
                semantic_similarity=round(semantic_sim, 3),
                skills_match_score=round(skills_score, 3),
                experience_match_score=round(exp_score, 3),
                composite_score=composite,
                matched_skills=matched_skills,
                missing_skills=missing_skills
            )

            ranked_results.append(
                CandidateMatchResult(
                    candidate_id=cand_id,
                    metadata=meta_obj,
                    metrics=metrics
                )
            )

        # 5. Sort by Composite Score Descending
        ranked_results.sort(key=lambda r: r.metrics.composite_score, reverse=True)
        top_candidates = ranked_results[:top_k]

        # 6. Deep LLM Evaluation for top N candidates
        if evaluate_llm_top_n > 0:
            for i, result in enumerate(top_candidates[:evaluate_llm_top_n]):
                # Retrieve document text from ChromaDB
                cand_record = self.vector_store.get_candidate(result.candidate_id)
                resume_text = cand_record["document"] if cand_record else result.metadata.summary
                evaluation = self.gemini_client.evaluate_candidate(
                    candidate=result.metadata,
                    candidate_resume_text=resume_text,
                    job_description=job_description
                )
                result.evaluation = evaluation

        return top_candidates

    def compute_interpretability_metrics(
        self,
        results: List[CandidateMatchResult],
        target_domain: Optional[str] = None
    ) -> Dict[str, Any]:
        """Calculate summary interpretability and evaluation metrics across the ranked shortlist."""
        if not results:
            return {
                "precision_at_k": 0.0,
                "mean_composite_score": 0.0,
                "avg_semantic_similarity": 0.0,
                "avg_skills_coverage": 0.0,
                "candidate_count": 0
            }

        k = len(results)
        domain_matches = 0
        composite_sum = 0.0
        semantic_sum = 0.0
        skills_sum = 0.0

        for r in results:
            composite_sum += r.metrics.composite_score
            semantic_sum += r.metrics.semantic_similarity
            skills_sum += r.metrics.skills_match_score
            if target_domain and r.metadata.domain.lower() == target_domain.lower():
                domain_matches += 1

        precision_at_k = round(domain_matches / k, 2) if target_domain else 1.0

        return {
            "precision_at_k": precision_at_k,
            "mean_composite_score": round(composite_sum / k, 1),
            "avg_semantic_similarity": round((semantic_sum / k) * 100, 1),
            "avg_skills_coverage": round((skills_sum / k) * 100, 1),
            "candidate_count": k
        }
