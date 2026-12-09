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
    # Optional usage analytics (shared "events" table with the other portfolio demos)
    analytics_database_url: str | None = None
    # Optional Cloudflare Turnstile on /ask (both needed)
    turnstile_sitekey: str | None = None
    turnstile_secret: str | None = None
    # Public demo limits (per client IP + daily total). Behind a proxy set TRUST_PROXY=true.
    trust_proxy: bool = False
    warmup: bool = True
    ask_per_ip_per_hour: int = 20
    ask_daily_cap: int = 300
    search_per_ip_per_min: int = 30
    search_daily_cap: int = 5000


@lru_cache
def settings() -> Settings:
    return Settings()
