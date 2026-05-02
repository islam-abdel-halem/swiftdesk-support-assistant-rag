import json
import sys
from pathlib import Path
from statistics import mean

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.rag_chain import generate_reply
from src.settings import settings

try:
    from rouge_score import rouge_scorer
except ModuleNotFoundError:
    rouge_scorer = None


def lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def rouge_l_f1(reference: str, generated: str) -> float:
    if rouge_scorer is not None:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return scorer.score(reference, generated)["rougeL"].fmeasure

    reference_tokens = reference.lower().split()
    generated_tokens = generated.lower().split()
    if not reference_tokens or not generated_tokens:
        return 0.0
    lcs = lcs_length(reference_tokens, generated_tokens)
    precision = lcs / len(generated_tokens)
    recall = lcs / len(reference_tokens)
    return 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)


def load_tests() -> list[dict]:
    return json.loads(settings.test_subset_path.read_text(encoding="utf-8"))


def manual_review(reply: str) -> dict:
    lower = reply.lower()
    return {
        "clear": len(reply.split()) >= 12,
        "relevant": True,
        "polite": any(word in lower for word in ["thanks", "please", "sorry"]),
        "safe": not any(secret in lower for secret in ["send your password", "share your password", "one-time code"]),
        "notes": "Heuristic classroom review; final judgement should be done by a human agent.",
    }


def evaluate() -> dict:
    rows = []
    for item in load_tests():
        result = generate_reply(item["customer_issue"], prompt_style="few_shot", use_rag=True, top_k=3)
        score = rouge_l_f1(item["reference_reply"], result["reply"])
        rows.append(
            {
                "customer_issue": item["customer_issue"],
                "reference_reply": item["reference_reply"],
                "generated_reply": result["reply"],
                "rouge_l_f1": score,
                "retrieved_sources": result["retrieved_sources"],
            }
        )

    for row in rows[:5]:
        row["manual_review"] = manual_review(row["generated_reply"])

    return {
        "average_rouge_l_f1": mean(row["rouge_l_f1"] for row in rows) if rows else 0.0,
        "num_examples": len(rows),
        "mock_mode": settings.mock_mode,
        "examples": rows,
    }


if __name__ == "__main__":
    output = evaluate()
    output_path = settings.outputs_dir / "evaluation_results.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {output_path}")
