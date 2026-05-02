from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
import os


ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")


class Settings:
    google_api_key: Optional[str] = os.getenv("GOOGLE_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
    mock_mode: bool = os.getenv("MOCK_MODE", "true").lower() == "true"
    chroma_dir: Path = ROOT_DIR / os.getenv("CHROMA_DIR", "chroma_db")
    dataset_path: Path = ROOT_DIR / os.getenv("DATASET_PATH", "data/support_conversations.csv")
    test_subset_path: Path = ROOT_DIR / "data/test_subset.json"
    outputs_dir: Path = ROOT_DIR / "outputs"


settings = Settings()
settings.outputs_dir.mkdir(exist_ok=True)
