import argparse
import json
import sys
from pathlib import Path

import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.settings import ROOT_DIR


ISSUE_CANDIDATES = [
    "customer_issue",
    "ticket_text",
    "ticket",
    "subject",
    "body",
    "description",
    "message",
    "customer_message",
]
REPLY_CANDIDATES = [
    "reference_reply",
    "agent_answer",
    "answer",
    "response",
    "reply",
    "resolution",
    "agent_response",
]


def first_existing(columns: list[str], candidates: list[str]) -> str | None:
    lookup = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def find_csv_files(input_dir: Path) -> list[Path]:
    if input_dir.is_file() and input_dir.suffix.lower() == ".csv":
        return [input_dir]
    return sorted(input_dir.glob("*.csv"))


def prepare_dataset(input_dir: Path, limit: int, output_path: Path, test_path: Path) -> pd.DataFrame:
    frames = []
    for csv_path in find_csv_files(input_dir):
        frame = pd.read_csv(csv_path)
        issue_col = first_existing(list(frame.columns), ISSUE_CANDIDATES)
        reply_col = first_existing(list(frame.columns), REPLY_CANDIDATES)
        if not issue_col or not reply_col:
            continue

        normalized = pd.DataFrame(
            {
                "customer_issue": frame[issue_col],
                "reference_reply": frame[reply_col],
                "priority": frame.get("priority", ""),
                "queue": frame.get("queue", frame.get("category", "")),
                "label": frame.get("label", frame.get("tag", "")),
                "language": frame.get("language", frame.get("lang", "en")),
            }
        )
        frames.append(normalized)

    if not frames:
        raise FileNotFoundError(
            "No usable CSV found. Put the Kaggle CSV in data/raw or pass --input-dir to a CSV file."
        )

    dataset = pd.concat(frames, ignore_index=True)
    dataset = dataset.dropna(subset=["customer_issue", "reference_reply"])
    dataset["language"] = dataset["language"].fillna("en").astype(str).str.lower()
    dataset = dataset[dataset["language"].str.startswith("en") | (dataset["language"] == "")]
    dataset = dataset.drop_duplicates(subset=["customer_issue", "reference_reply"]).head(limit)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)

    test_rows = dataset[["customer_issue", "reference_reply"]].head(10).to_dict(orient="records")
    test_path.write_text(json.dumps(test_rows, indent=2), encoding="utf-8")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Kaggle support tickets for SwiftDesk RAG.")
    parser.add_argument("--input-dir", default=str(ROOT_DIR / "data/raw"))
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", default=str(ROOT_DIR / "data/support_conversations.csv"))
    parser.add_argument("--test-output", default=str(ROOT_DIR / "data/test_subset.json"))
    args = parser.parse_args()

    dataset = prepare_dataset(Path(args.input_dir), args.limit, Path(args.output), Path(args.test_output))
    print(f"Prepared {len(dataset)} rows at {args.output}")


if __name__ == "__main__":
    main()
