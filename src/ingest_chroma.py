import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document

from src.rag_chain import get_vectorstore, load_dataset
from src.settings import settings


def ingest(limit: int | None = None) -> int:
    dataframe = load_dataset()
    if limit:
        dataframe = dataframe.head(limit)

    documents = []
    ids = []
    for index, row in dataframe.reset_index(drop=True).iterrows():
        issue = str(row["customer_issue"])
        reply = str(row["reference_reply"])
        documents.append(
            Document(
                page_content=f"Customer issue: {issue}\nApproved reply: {reply}",
                metadata={
                    "customer_issue": issue,
                    "reference_reply": reply,
                    "priority": str(row.get("priority", "")),
                    "queue": str(row.get("queue", "")),
                    "label": str(row.get("label", "")),
                    "source": str(settings.dataset_path.name),
                },
            )
        )
        ids.append(f"ticket-{index}")

    vectorstore = get_vectorstore()
    if documents:
        vectorstore.add_documents(documents, ids=ids)
    return len(documents)


if __name__ == "__main__":
    count = ingest()
    print(f"Ingested {count} support examples into {settings.chroma_dir}")
