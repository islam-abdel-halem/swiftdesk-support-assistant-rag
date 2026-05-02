# SwiftDesk IT Support Assistant Final Report

## Project Summary

SwiftDesk is a local RAG-based IT support drafting assistant. A user enters a customer issue, the system optionally retrieves similar approved support examples from Chroma DB, and Gemini drafts a concise response for human review.

## Prompt Design

The project includes three prompt styles:

- Zero-shot: asks Gemini to draft a support reply from the issue only.
- Few-shot: includes retrieved approved examples as style and content guidance.
- Reasoned: asks the model to consider category and risk internally, then output only the final customer-facing reply.

All styles include safety rules: do not request passwords, one-time codes, full card numbers, or government IDs; escalate risky cases; and avoid claiming actions were completed.

## RAG Design

The normalized dataset uses two required fields: `customer_issue` and `reference_reply`. `src/ingest_chroma.py` embeds each support example and stores it in a local Chroma collection. At generation time, `src/rag_chain.py` retrieves the top similar examples and passes them into the prompt.

The project supports `MOCK_MODE=true`, which uses deterministic local embeddings and mock responses for offline classroom demos.

## Evaluation

`src/evaluation_script.py` runs at least 10 test examples and scores generated replies against reference replies using ROUGE-L F1. It also adds a simple manual review section for 5 examples covering clarity, relevance, politeness, and safety.

## Limitations

ROUGE-L is useful for comparing text overlap, but it does not fully measure support quality, factual accuracy, or policy compliance. The small sample dataset is for demonstration; stronger results require preparing a larger English subset from the Kaggle dataset and reviewing retrieved examples.

## Responsible AI Decisions

Generated replies are drafts only. Human review is mandatory before sending. The assistant avoids sensitive credential requests, uses respectful language, and escalates security, data loss, billing verification, legal, and compliance cases.
