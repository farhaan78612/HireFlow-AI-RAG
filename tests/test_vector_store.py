import pytest
import shutil
from pathlib import Path
from src.vector_store import ResumeVectorStore
from src.schemas import CandidateMetadata


@pytest.fixture
def temp_vector_store(tmp_path):
    """Fixture providing an isolated ChromaDB persistent store for testing."""
    chroma_dir = tmp_path / "test_chroma"
    store = ResumeVectorStore(persist_dir=str(chroma_dir))
    yield store
    # Cleanup
    shutil.rmtree(chroma_dir, ignore_errors=True)


def test_vector_store_upsert_and_query(temp_vector_store):
    """Test adding candidates to ChromaDB and querying with embeddings."""
    assert temp_vector_store.count() == 0

    cand1 = CandidateMetadata(
        candidate_id="cand_v_01",
        name="Candidate Alpha",
        email="alpha@test.com",
        years_of_experience=5.0,
        domain="Tech",
        skills=["Python", "FastAPI"]
    )

    # 768-dim mock vector with high first component
    vec1 = [0.0] * 768
    vec1[0] = 1.0

    temp_vector_store.upsert_candidate(
        candidate_id=cand1.candidate_id,
        embedding=vec1,
        document_text="Experienced Python FastAPI backend developer.",
        metadata=cand1
    )

    assert temp_vector_store.count() == 1

    # Query with identical vector
    results = temp_vector_store.query(query_embedding=vec1, top_k=1)
    assert len(results["ids"][0]) == 1
    assert results["ids"][0][0] == "cand_v_01"
    # Cosine distance should be very close to 0.0 for identical vector
    assert results["distances"][0][0] < 0.01

    # Fetch document
    record = temp_vector_store.get_candidate("cand_v_01")
    assert record is not None
    assert "FastAPI" in record["document"]

    # Delete candidate
    temp_vector_store.delete_candidate("cand_v_01")
    assert temp_vector_store.count() == 0
