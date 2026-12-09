from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag_evals"
    # Local ONNX models via fastembed: no API key, deterministic, runs in CI.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    model_cache: Path = ROOT / ".cache" / "models"
    corpus_path: Path = ROOT / "data" / "corpus.jsonl.gz"
    golden_path: Path = ROOT / "evals" / "golden.yaml"
    chunk_words: int = 180
    chunk_overlap: int = 40
    # Optional, for /ask and answer-quality evals.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-flash-latest"


@lru_cache
def settings() -> Settings:
    return Settings()
