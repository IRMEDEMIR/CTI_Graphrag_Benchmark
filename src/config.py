
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
import os

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    gemini_model: str
    embedding_model: str

    @property
    def reports_path(self) -> Path:
        return PROJECT_ROOT / "data" / "raw" / "cti_reports.json"

    @property
    def graph_path(self) -> Path:
        return PROJECT_ROOT / "data" / "processed" / "graph.json"

    @property
    def results_dir(self) -> Path:
        return PROJECT_ROOT / "results"


@lru_cache
def get_settings() -> Settings:
    api_key = os.getenv("GOOGLE_API_KEY")
    model = os.getenv("GEMINI_MODEL")

    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY .env dosyasında tanımlanmamış."
        )

    if not model:
        raise RuntimeError(
            "GEMINI_MODEL .env dosyasında tanımlanmamış."
        )

    return Settings(
        google_api_key=api_key,
        gemini_model=model,
        embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL",
            "gemini-embedding-001"
        )
    )
