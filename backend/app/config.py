"""Environment-based configuration for the ICMR Clinical KG QA System."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[str(PROJECT_ROOT / ".env"), str(BACKEND_DIR / ".env")],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "ICMR Clinical Knowledge Graph QA System"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Data paths
    DATA_DIR: Path = BACKEND_DIR / "data"
    RAW_PDF_DIR: Path = BACKEND_DIR / "data" / "raw"
    PROCESSED_DIR: Path = BACKEND_DIR / "data" / "processed"
    INDEX_DIR: Path = BACKEND_DIR / "data" / "indexes"

    # Neo4j
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "password"
    NEO4J_DATABASE: str = "neo4j"
    GRAPH_FALLBACK_ENABLED: bool = True

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_LLM_MODEL: str = "qwen2.5:3b"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    LLM_TIMEOUT_SECONDS: int = 120

    # Vector & Embeddings
    EMBEDDING_BACKEND: str = "sentence-transformers"
    SENTENCE_TRANSFORMER_MODEL: str = "all-MiniLM-L6-v2"
    VECTOR_INDEX_TYPE: str = "faiss"

    # Retrieval
    TOP_K_RETRIEVAL: int = 5
    MIN_RELEVANCE_THRESHOLD: float = 0.22
    ABSTENTION_THRESHOLD: float = 0.25

    # Ingestion
    MAX_DOWNLOAD_RETRIES: int = 3
    REQUEST_TIMEOUT_SECONDS: int = 45
    OCR_ENABLED: bool = True
    TESSERACT_CMD: str = ""

    def ensure_directories(self) -> None:
        for path in (self.DATA_DIR, self.RAW_PDF_DIR, self.PROCESSED_DIR, self.INDEX_DIR):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
