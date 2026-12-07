import os
import time
import json
import hashlib
import numpy as np
from typing import List, Optional, Union
from google import genai
from google.genai import types

from src.config import settings
from src.schemas import CandidateEvaluation, CandidateMetadata, JobDescriptionSchema


class GeminiClient:
    """Wrapper for Google Gemini API handling embeddings and structured candidate evaluations."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        embedding_model: Optional[str] = None,
        llm_model: Optional[str] = None
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or settings.GEMINI_API_KEY
        self.embedding_model = embedding_model or settings.EMBEDDING_MODEL
        self.llm_model = llm_model or settings.LLM_MODEL
        self._client: Optional[genai.Client] = None

        if self.is_configured:
            try:
                self._client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"Warning: Failed to initialize Gemini Client: {e}")

    @property
    def is_configured(self) -> bool:
        """Return True if an API key is set and not a placeholder."""
        return bool(self.api_key and self.api_key.strip() and not self.api_key.startswith("your_"))

    def set_api_key(self, api_key: str) -> None:
        """Update API key dynamically (e.g. from Streamlit sidebar)."""
        self.api_key = api_key.strip()
        if self.is_configured:
            self._client = genai.Client(api_key=self.api_key)

    def _generate_mock_embedding(self, text: str, dim: int = 768) -> List[float]:
        """Generate a deterministic fast normalized pseudo-embedding when offline or without API key."""
        vec = np.zeros(dim, dtype=np.float32)
        words = text.lower().split()[:300]
        for i, word in enumerate(words):
            h = hash(word)
            idx = abs(h) % dim
            sign = 1.0 if (abs(h) >> 4) % 2 == 0 else -1.0
            vec[idx] += sign * (1.0 / (1.0 + (i * 0.02)))

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def get_document_embedding(self, text: str, max_retries: int = 3) -> List[float]:
        """Generate embedding vector for a candidate resume with task_type='RETRIEVAL_DOCUMENT'."""
        if not self.is_configured or self._client is None:
            return self._generate_mock_embedding(text)

        # Truncate text if excessively long to fit token limits
        truncated = text[:8000]

        for attempt in range(max_retries):
            try:
                response = self._client.models.embed_content(
                    model=self.embedding_model,
                    contents=truncated,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT",
                        output_dimensionality=768
                    )
                )
                if response.embeddings and len(response.embeddings) > 0:
                    return response.embeddings[0].values
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "quota" in err_str.lower():
                    time.sleep(2 ** attempt + 1)
                else:
                    print(f"Gemini embedding error: {e}. Falling back to deterministic embedding.")
                    return self._generate_mock_embedding(text)

        return self._generate_mock_embedding(text)

    def get_query_embedding(self, query_text: str, max_retries: int = 3) -> List[float]:
        """Generate embedding vector for a Job Description with task_type='RETRIEVAL_QUERY'."""
        if not self.is_configured or self._client is None:
            return self._generate_mock_embedding(query_text)

        truncated = query_text[:8000]

        for attempt in range(max_retries):
            try:
                response = self._client.models.embed_content(
                    model=self.embedding_model,
                    contents=truncated,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_QUERY",
                        output_dimensionality=768
                    )
                )
                if response.embeddings and len(response.embeddings) > 0:
                    return response.embeddings[0].values
                break
            except Exception as e:
                err_str = str(e)
                if "429" in err_str or "quota" in err_str.lower():
                    time.sleep(2 ** attempt + 1)
                else:
                    print(f"Gemini query embedding error: {e}. Falling back to deterministic embedding.")
                    return self._generate_mock_embedding(query_text)

        return self._generate_mock_embedding(query_text)

    def evaluate_candidate(
        self,
        candidate: CandidateMetadata,
        candidate_resume_text: str,
        job_description: Union[JobDescriptionSchema, str],
        max_retries: int = 2
    ) -> CandidateEvaluation:
        """Generate structured candidate qualitative evaluation using Gemini and Pydantic schema."""
        jd_text = (
            job_description.description_text or job_description.title
            if isinstance(job_description, JobDescriptionSchema)
            else str(job_description)
        )

        # Offline / fallback mock evaluation if API key is not configured
        if not self.is_configured or self._client is None:
            return self._fallback_evaluation(candidate, jd_text)

        prompt = f"""
You are a Senior Recruiter and Executive Talent Evaluator.
Carefully evaluate the following candidate against the Job Description.

Candidate Profile:
- ID: {candidate.candidate_id}
- Name: {candidate.name}
- Years of Experience: {candidate.years_of_experience}
- Experience Level: {candidate.experience_level}
- Extracted Skills: {', '.join(candidate.skills)}
- Education: {candidate.education}

Candidate Resume Text:
\"\"\"
{candidate_resume_text[:4000]}
\"\"\"

Job Description:
\"\"\"
{jd_text[:4000]}
\"\"\"

Evaluate the candidate objectively:
1. Provide an overall fit score (0.0 to 100.0) based on role requirements.
2. Provide a confidence score (0.0 to 1.0).
3. Select a hiring recommendation: "Strong Match", "Potential Match", "Borderline / Needs Review", or "Not a Fit".
4. List 3 to 5 key strengths directly relevant to the role.
5. List 2 to 4 notable gaps, missing skills, or experience deficits.
6. Provide role alignment analysis explaining the reasoning.
7. Formulate 3 targeted interview questions to probe the candidate's gaps and verify claimed strengths.
"""

        for attempt in range(max_retries):
            try:
                response = self._client.models.generate_content(
                    model=self.llm_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=CandidateEvaluation,
                        temperature=0.2,
                    )
                )
                if response.text:
                    evaluation = CandidateEvaluation.model_validate_json(response.text)
                    return evaluation
            except Exception as e:
                err_str = str(e)
                if ("429" in err_str or "quota" in err_str.lower()) and attempt < (max_retries - 1):
                    time.sleep(2)
                else:
                    return self._fallback_evaluation(candidate, jd_text)

        return self._fallback_evaluation(candidate, jd_text)

    def _fallback_evaluation(self, candidate: CandidateMetadata, jd_text: str) -> CandidateEvaluation:
        """Deterministic heuristic evaluation when offline or API call is unavailable."""
        jd_lower = jd_text.lower()
        matched_skills = [s for s in candidate.skills if s.lower() in jd_lower]
        total_skills = max(1, len(candidate.skills))
        skill_ratio = len(matched_skills) / total_skills

        # Estimate score based on skill overlap and experience
        base_score = min(95.0, max(40.0, (skill_ratio * 60.0) + (min(candidate.years_of_experience, 10.0) * 3.5)))

        if base_score >= 80:
            recommendation = "Strong Match"
        elif base_score >= 65:
            recommendation = "Potential Match"
        elif base_score >= 50:
            recommendation = "Borderline / Needs Review"
        else:
            recommendation = "Not a Fit"

        strengths = [
            f"Demonstrated experience in {s}" for s in matched_skills[:4]
        ] or [f"Relevant background in {candidate.domain}"]

        gaps = [
            f"Requires verification of domain-specific tooling in {candidate.domain}",
            "Further probing needed on deep system architectural decisions"
        ]

        questions = [
            f"How have you applied {matched_skills[0] if matched_skills else 'your core technical skills'} to solve complex challenges?",
            f"Can you walk us through a recent project where you handled cross-functional responsibilities?",
            "What strategies do you employ when learning new technologies or adapting to evolving project requirements?"
        ]

        return CandidateEvaluation(
            candidate_id=candidate.candidate_id,
            overall_fit_score=round(base_score, 1),
            confidence_score=0.85,
            hiring_recommendation=recommendation,
            key_strengths=strengths,
            gaps_and_weaknesses=gaps,
            role_alignment_analysis=(
                f"Candidate exhibits a solid background in {candidate.domain} with {candidate.years_of_experience} "
                f"years of experience. They display relevant skills including {', '.join(matched_skills[:3]) or 'foundational skills'}, "
                f"aligning favorably with the position."
            ),
            suggested_interview_questions=questions
        )
