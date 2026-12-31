# Enterprise RAG Agent

A local-first document intelligence application built with React, FastAPI, LangChain, ChromaDB, Hugging Face sentence embeddings, and Ollama. It supports document-grounded question answering, page-aware retrieval, source citations, and Prometheus/Grafana observability.

## Features

- Upload and index PDF, TXT, and Markdown (`.md` / `.markdown`) files (25 MB per file).
- Extract PDF text page by page; TXT/Markdown are indexed as page 1.
- Chunk documents with overlap and store embeddings in persistent ChromaDB.
- Search across all indexed documents or constrain retrieval to one document.
- Detect explicit page references such as `page 3` and `pages 2-4`.
- Generate answers with Ollama (`llama3.2:3b` by default), with document-only grounding instructions.
- Return clickable source citations. PDF citations open at the cited page; text documents open in the browser.
- Monitor requests, errors, retrieval/generation latency, chunk counts, and retrieval modes using Prometheus and Grafana.
- Run a small JSONL regression evaluation for answer presence, citations, and expected-keyword recall.

## Architecture

```text
React + Vite UI
      | HTTP / JSON + multipart upload
      v
FastAPI backend -----> Ollama (llama3.2:3b)
      |
      +----> Hugging Face embeddings (all-MiniLM-L6-v2)
      |
      +----> ChromaDB (persistent vector store)
      |
      +----> /metrics ----> Prometheus ----> Grafana dashboard
```

## Requirements

- Python 3.10 or newer (3.11 recommended)
- Node.js 20.19+ or 22.12+
- Docker Desktop (for Prometheus/Grafana)
- Ollama installed and running
- At least enough memory/disk for the embedding model, ChromaDB, and local LLM

## 1. Start Ollama

```bash
ollama serve
```

In another terminal, download the configured model:

```bash
ollama pull llama3.2:3b
```

If you use a different model, update `model` in `backend/main.py`.

## 2. Start the backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The first start may download the Hugging Face embedding model. Keep this terminal running.

- API: http://127.0.0.1:8000
- Swagger docs: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Prometheus metrics: http://127.0.0.1:8000/metrics

## 3. Start the frontend

Open a new terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite (normally http://localhost:5173). To change the API endpoint, create `frontend/.env.local` with:

```dotenv
VITE_API_URL=http://127.0.0.1:8000
```

Restart Vite after changing environment variables.

## 4. Start monitoring

Keep the backend running. From the project root:

```bash
docker compose up -d
```

- Prometheus: http://localhost:9090
- Grafana: http://localhost:3001
- Initial Grafana login: `admin` / `change-this-password`

Change the Grafana password after the first login. The Prometheus datasource and dashboard are provisioned automatically. In Prometheus, open **Status → Targets** and verify `enterprise-rag-agent` is `UP`.

To stop monitoring:

```bash
docker compose down
```

To stop and also remove monitoring data volumes (destructive):

```bash
docker compose down -v
```

## 5. Evaluate retrieval and answers

Create your own evaluation set from facts in documents you have uploaded. The repository intentionally does not include private uploaded documents or a document-specific evaluation set.

```bash
cp evaluation/eval_dataset.example.jsonl evaluation/eval_dataset.jsonl
```

Edit each JSONL line. Required fields:

- `question`: a question answerable from your uploaded document.
- `document`: exact indexed filename, or `null` to query all documents.
- `expected_keywords`: short terms/phrases that a correct answer should contain.
- `expected_pages`: optional reference page numbers for your own records.

Run:

From the project root (in a new terminal):

```bash
source backend/venv/bin/activate
python evaluation/evaluate.py
```

The script reports non-empty answer rate, citation coverage, and mean expected-keyword recall. These are lightweight regression indicators, not semantic faithfulness or a full RAGAS score. Review answers and citations manually before relying on the system for high-impact decisions.

## 6. Basic verification

```bash
curl http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/metrics | head
```

Build-check the frontend:

```bash
cd frontend
npm run build
```

Suggested manual test cases:

1. Upload a text-based PDF and ask a question whose answer is on a known page.
2. Ask `Summarize page 2` and verify the citation page.
3. Upload a TXT and a Markdown file and ask questions about each.
4. Select **All Documents** and ask a cross-document question.
5. Delete a document through the API (`DELETE /documents/{filename}`) and confirm it disappears from `/documents`.
6. Send a few chat requests and check Prometheus metrics and Grafana panels.
7. Test a scanned PDF; the current parser does not perform OCR and will report that no readable text was found.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Health response |
| GET | `/metrics` | Prometheus metrics |
| GET | `/documents` | List indexed documents |
| POST | `/upload` | Upload PDF/TXT/Markdown |
| POST | `/chat` | Ask a document-grounded question |
| DELETE | `/documents/{filename}` | Delete indexed document and stored file |
| GET | `/files/{filename}` | Open uploaded source file |

## Important limitations

- Scanned/image-only PDFs need OCR; OCR is not included.
- TXT/Markdown citations use page 1 because those formats do not have native page numbers.
- The local evaluation script is a lightweight keyword/citation regression check; it does not independently prove faithfulness, correctness, or citation entailment.
- The default LLM and embedding models run locally, but initial model downloads require internet access.
- The monitoring stack observes the local API; it does not monitor Ollama internals or host hardware by default.

## Project structure

```text
ai-knowledge-assistant/
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   ├── uploads/                 # created at runtime; ignored by Git
│   └── chroma_db/               # created at runtime; ignored by Git
├── frontend/
│   ├── src/
│   └── package.json
├── evaluation/
│   ├── evaluate.py
│   └── eval_dataset.example.jsonl
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
├── docker-compose.yml
└── README.md
```
