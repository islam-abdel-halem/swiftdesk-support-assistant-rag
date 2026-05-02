# SwiftDesk IT Support Assistant RAG

A practical capstone project for drafting IT support replies with Gemini, LangChain, Chroma DB, FastAPI, and Streamlit.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Keep `MOCK_MODE=true` for an offline classroom demo. To use Gemini, set `GOOGLE_API_KEY` in `.env` and change `MOCK_MODE=false`.

## Prepare Data

The repository includes a small sample dataset in `data/support_conversations.csv`. To download the recommended Kaggle dataset:

```python
import kagglehub
path = kagglehub.dataset_download("tobiasbueck/multilingual-customer-support-tickets")
print("Path to dataset files:", path)
```

Place the CSV files under `data/raw/`, then run:

```powershell
python src/prepare_kaggle_dataset.py --input-dir data/raw --limit 1000
```

## Build Chroma DB

```powershell
python src/ingest_chroma.py
```

In `MOCK_MODE=true`, deterministic local embeddings are used. With `MOCK_MODE=false`, Gemini embeddings are used.

## Run Prompt Experiments and Evaluation

```powershell
python src/gemini_basics.py
python src/evaluation_script.py
```

Outputs are saved in `outputs/baseline_outputs.json` and `outputs/evaluation_results.json`.

## Run Backend

```powershell
uvicorn backend.main:app --reload
```

Endpoints:

- `GET /health`
- `POST /generate`

Example payload:

```json
{
  "customer_issue": "I cannot access my account after resetting my password.",
  "prompt_style": "few_shot",
  "use_rag": true,
  "top_k": 3
}
```

## Run Frontend

Start the backend first, then:

```powershell
streamlit run frontend/app.py
```

## Responsible AI

Every generated reply is a draft. Human review is mandatory before sending to customers. See `config/RAI_Config.yaml`.
