import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """Application settings validated by Pydantic."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Gemini API Configuration
    GEMINI_API_KEY: str = Field(default="", description="Google Gemini API Key")
    EMBEDDING_MODEL: str = Field(default="gemini-embedding-001", description="Gemini text embedding model")
    LLM_MODEL: str = Field(default="gemini-3.5-flash-lite", description="Gemini LLM model for candidate evaluation")

    # Local Storage & Database Paths
    CHROMA_PERSIST_DIR: str = Field(default="./data/chroma_db", description="ChromaDB persistent directory")
    REGISTRY_CSV_PATH: str = Field(default="./data/candidate_registry.csv", description="Candidate CSV registry path")
    RESUMES_DIR: str = Field(default="./data/resumes", description="Resumes storage directory")
    SAMPLE_JDS_DIR: str = Field(default="./data/sample_jds", description="Sample job descriptions directory")
    GOLDEN_DATASET_PATH: str = Field(default="./data/eval_golden_dataset.json", description="Golden evaluation benchmark dataset")
    OFFLINE_EVAL_HISTORY_PATH: str = Field(default="./data/offline_eval_history.csv", description="Offline benchmark history CSV")
    ONLINE_EVAL_LOGS_PATH: str = Field(default="./data/online_eval_logs.csv", description="Online telemetry logs CSV")

    # Default Priority Weights for Match Scoring
    DEFAULT_SEMANTIC_WEIGHT: float = Field(default=0.50, description="Weight for semantic vector similarity")
    DEFAULT_SKILLS_WEIGHT: float = Field(default=0.30, description="Weight for extracted skill overlap")
    DEFAULT_EXPERIENCE_WEIGHT: float = Field(default=0.20, description="Weight for years of experience match")

    @property
    def has_api_key(self) -> bool:
        """Returns True if a valid API key is present."""
        return bool(self.GEMINI_API_KEY and self.GEMINI_API_KEY.strip() and not self.GEMINI_API_KEY.startswith("your_"))

    def ensure_directories(self) -> None:
        """Ensure all required local directories exist."""
        Path(self.CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.RESUMES_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.SAMPLE_JDS_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.REGISTRY_CSV_PATH).parent.mkdir(parents=True, exist_ok=True)


# Singleton settings instance
settings = Settings()
settings.ensure_directories()
