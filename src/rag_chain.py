from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.prompts import build_prompt
from src.settings import settings


class MockEmbeddings:
    """Small deterministic embedding class for offline demos."""

    def __init__(self, size: int = 384):
        self.size = size

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.size
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.size
            vector[index] += 1.0
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings():
    if settings.mock_mode:
        return MockEmbeddings()

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is required when MOCK_MODE=false.")
    return GoogleGenerativeAIEmbeddings(model=settings.embedding_model, google_api_key=settings.google_api_key)


def get_vectorstore(persist_directory: Path | None = None):
    from langchain_chroma import Chroma

    return Chroma(
        collection_name="swiftdesk_support",
        embedding_function=get_embeddings(),
        persist_directory=str(persist_directory or settings.chroma_dir),
    )


def retrieve_examples(customer_issue: str, top_k: int = 3) -> list[dict[str, Any]]:
    if top_k <= 0:
        return []

    if settings.mock_mode:
        return retrieve_examples_from_csv(customer_issue, top_k)

    try:
        vectorstore = get_vectorstore()
        results = vectorstore.similarity_search_with_score(customer_issue, k=top_k)
        examples = []
        for document, score in results:
            metadata = dict(document.metadata)
            examples.append(
                {
                    "customer_issue": metadata.get("customer_issue", document.page_content),
                    "reference_reply": metadata.get("reference_reply", ""),
                    "score": float(score),
                    "source": metadata.get("source", "support_conversations.csv"),
                }
            )
        if examples:
            return examples
    except Exception:
        if not settings.mock_mode:
            raise

    return retrieve_examples_from_csv(customer_issue, top_k)


def retrieve_examples_from_csv(customer_issue: str, top_k: int = 3) -> list[dict[str, Any]]:
    dataframe = load_dataset()
    query_terms = set(customer_issue.lower().split())
    examples = []
    for _, row in dataframe.iterrows():
        issue = str(row["customer_issue"])
        terms = set(issue.lower().split())
        overlap = len(query_terms.intersection(terms))
        score = 1.0 / math.sqrt(overlap + 1.0)
        examples.append(
            {
                "customer_issue": issue,
                "reference_reply": str(row["reference_reply"]),
                "score": score,
                "source": settings.dataset_path.name,
            }
        )
    return sorted(examples, key=lambda item: item["score"])[:top_k]


def mock_generate(customer_issue: str, retrieved_examples: list[dict] | None = None) -> str:
    issue_lower = customer_issue.lower()
    if "phishing" in issue_lower or ("password" in issue_lower and "email" in issue_lower):
        return (
            "Please do not reply to that email or share any password or code. Forward the message to the security "
            "team for review, then delete it from your inbox."
        )
    if "password" in issue_lower or "locked" in issue_lower or "login" in issue_lower:
        return (
            "Thanks for contacting SwiftDesk. Please try a fresh password reset, check that Caps Lock is off, "
            "and wait briefly if the account was locked by repeated attempts. If you did not make those attempts, "
            "tell us right away so we can escalate to security."
        )
    if "vpn" in issue_lower:
        return (
            "Thanks for reporting this. Please disconnect and reconnect the VPN, confirm your device time is set "
            "automatically, and send us any VPN error message if internal sites still do not load."
        )
    if "license" in issue_lower or "billing" in issue_lower:
        return (
            "Thanks for the details. We will verify the renewal with billing and licensing. Please send the license "
            "ID or company account name, but do not send payment card details."
        )
    if retrieved_examples:
        return retrieved_examples[0]["reference_reply"]
    return (
        "Thanks for reaching out. Please try restarting the affected app or device and send any error message, "
        "timestamp, and device name if the issue continues so our team can investigate."
    )


def generate_reply(
    customer_issue: str,
    prompt_style: str = "few_shot",
    use_rag: bool = True,
    top_k: int = 3,
) -> dict[str, Any]:
    retrieved = retrieve_examples(customer_issue, top_k=top_k) if use_rag else []
    prompt = build_prompt(customer_issue, prompt_style, retrieved)

    if settings.mock_mode:
        reply = mock_generate(customer_issue, retrieved)
    else:
        import google.generativeai as genai

        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is required when MOCK_MODE=false.")
        genai.configure(api_key=settings.google_api_key)
        model = genai.GenerativeModel(settings.gemini_model)
        response = model.generate_content(prompt)
        reply = response.text.strip()

    return {
        "reply": reply,
        "retrieved_sources": retrieved,
        "prompt_style": prompt_style,
        "use_rag": use_rag,
        "mock_mode": settings.mock_mode,
    }


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    dataframe = pd.read_csv(path or settings.dataset_path)
    required = {"customer_issue", "reference_reply"}
    missing = required.difference(dataframe.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return dataframe.dropna(subset=["customer_issue", "reference_reply"])
