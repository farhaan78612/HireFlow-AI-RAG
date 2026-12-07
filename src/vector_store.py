import os
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings

from src.config import settings
from src.schemas import CandidateMetadata


class ResumeVectorStore:
    """Wrapper around persistent local ChromaDB for candidate resume embeddings."""

    COLLECTION_NAME = "hireflow_resumes"

    def __init__(self, persist_dir: Optional[str] = None):
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        os.makedirs(self.persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _sanitize_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Flatten complex fields like lists to ChromaDB-compatible primitive types."""
        sanitized = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)):
                sanitized[k] = v
            elif isinstance(v, list):
                sanitized[k] = ", ".join(str(item) for item in v)
            elif v is None:
                sanitized[k] = ""
            else:
                sanitized[k] = str(v)
        return sanitized

    def upsert_candidate(
        self,
        candidate_id: str,
        embedding: List[float],
        document_text: str,
        metadata: CandidateMetadata | Dict[str, Any]
    ) -> None:
        """Upsert a single candidate's embedding and metadata."""
        meta_dict = metadata.model_dump() if isinstance(metadata, CandidateMetadata) else metadata
        clean_meta = self._sanitize_metadata(meta_dict)

        self.collection.upsert(
            ids=[candidate_id],
            embeddings=[embedding],
            documents=[document_text],
            metadatas=[clean_meta]
        )

    def upsert_batch(
        self,
        candidate_ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[CandidateMetadata | Dict[str, Any]]
    ) -> None:
        """Batch upsert candidate resumes and embeddings into ChromaDB."""
        if not candidate_ids:
            return

        clean_metas = []
        for meta in metadatas:
            m_dict = meta.model_dump() if isinstance(meta, CandidateMetadata) else meta
            clean_metas.append(self._sanitize_metadata(m_dict))

        self.collection.upsert(
            ids=candidate_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=clean_metas
        )

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Query ChromaDB with a job description embedding, returning top matches and cosine distances."""
        current_count = self.count()
        if current_count == 0:
            return {"ids": [[]], "distances": [[]], "metadatas": [[]], "documents": [[]]}

        k = min(top_k, current_count)
        query_params: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": k,
            "include": ["metadatas", "documents", "distances"]
        }
        if where:
            query_params["where"] = where

        results = self.collection.query(**query_params)
        return results

    def get_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """Fetch candidate document and metadata by ID."""
        res = self.collection.get(ids=[candidate_id], include=["metadatas", "documents"])
        if res and res.get("ids") and len(res["ids"]) > 0:
            return {
                "id": res["ids"][0],
                "document": res["documents"][0] if res["documents"] else "",
                "metadata": res["metadatas"][0] if res["metadatas"] else {}
            }
        return None

    def delete_candidate(self, candidate_id: str) -> None:
        """Remove a candidate from the vector collection."""
        self.collection.delete(ids=[candidate_id])

    def count(self) -> int:
        """Return total number of candidate resumes currently indexed."""
        return self.collection.count()

    def clear_all(self) -> None:
        """Delete all vectors and recreate the collection."""
        self.client.delete_collection(name=self.COLLECTION_NAME)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
