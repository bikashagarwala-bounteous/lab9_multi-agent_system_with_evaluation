# ChatLog Insights

An end-to-end **agentic system that turns customer support chat logs into structured insights reports**, with observability, evaluation, and a Streamlit UI.

It consists of:

* **Backend (FastAPI + LangGraph pipeline + RAG + evaluation)**
* **Frontend (Streamlit UI for running and visualizing the pipeline)**

---

## 🧠 System Overview

```
                ┌──────────────────────┐
                │   Streamlit UI       │
                │   (Frontend)         │
                └─────────┬────────────┘
                          │ HTTP (FastAPI)
                          ▼
┌─────────────────────────────────────────────────────────┐
│                  FastAPI Backend                        │
│                                                         │
│  User Query                                             │
│      │                                                  │
│      ▼                                                  │
│  [Analyst Node]                                         │
│   - Embeddings (Gemini)                                 │
│   - RAG retrieval (ChromaDB)                            │
│   - Theme extraction                                    │
│      │                                                  │
│      ▼                                                  │
│  [Writer Node]                                          │
│   - Structured insights report                          │
│      │                                                  │
│      ▼                                                  │
│  [Editor Node]                                          │
│   - Fact checking + refinement                          │
│      │                                                  │
│      ▼                                                  │
│  [Moderation Node]                                      │
│   - Safety & PII filtering (Gemini)                    │
│      │                                                  │
│      ▼                                                  │
│  Final Insights Report                                  │
└─────────────────────────────────────────────────────────┘

Observability: LangSmith traces every step
Evaluation: Ragas scoring pipeline outputs
Vector DB: ChromaDB for retrieval
```

---

# 🧩 Tech Stack

## Backend

* **FastAPI** — REST API layer
* **LangGraph** — multi-agent orchestration (Analyst → Writer → Editor)
* **LangSmith** — tracing & observability
* **ChromaDB** — vector database (RAG)
* **Gemini API** — embeddings + generation + moderation
* **Ragas** — retrieval + response evaluation

## Frontend

* **Streamlit** — UI for running and visualizing pipeline
* **httpx** — API communication with backend

---

# 📁 Project Structure

## Backend

```
backend/
├── app/
│   ├── main.py
│   ├── core/config.py
│   ├── db/chroma.py
│   ├── models/schemas.py
│   ├── services/
│   │   ├── embeddings.py
│   │   ├── retrieval.py
│   │   ├── moderation.py
│   │   ├── evaluation.py
│   │   └── pipeline/
│   │       ├── state.py
│   │       ├── nodes.py
│   │       └── graph.py
│   └── api/routes/
│       ├── pipeline.py
│       └── evaluation.py
├── data/chat_logs.json
├── scripts/ingest.py
└── requirements.txt
```

## Frontend

```
frontend/
├── app.py
├── pages/
│   ├── 1_pipeline.py
│   ├── 2_evaluation.py
│   └── 3_ingest.py
├── services/api_client.py
├── components/ui.py
├── config.py
└── requirements.txt
```

---

# ⚙️ Setup Instructions

## 1. Clone & Backend Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# Add GOOGLE_API_KEY and LANGCHAIN_API_KEY
```

---

## 2. Ingest Chat Logs

```bash
python -m scripts.ingest
```

---

## 3. Start Backend API

```bash
uvicorn app.main:app --reload --port 8000
```

Backend runs at:

```
http://localhost:8000
```

---

## 4. Frontend Setup

```bash
cd frontend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Optional: set API_BASE_URL
```

---

## 5. Run Frontend

```bash
streamlit run app.py
```

Frontend runs at:

```
http://localhost:8501
```

---

# 🚀 How to Use

## 1. Ingest Data

* Go to **Ingest page**
* Click “Start ingestion”
* Loads chat logs into ChromaDB

---

## 2. Run Pipeline

* Go to **Pipeline page**
* Enter query (e.g. “What are common user issues?”)
* View:

  * Analyst output
  * Writer report
  * Editor refined report
  * Moderation result

---

## 3. Evaluation (Ragas)

* Paste:

  * Query
  * Contexts
  * Response
* Get:

  * Faithfulness
  * Relevance
  * Answer quality scores

---

# 📊 Observability (LangSmith)

All backend runs are automatically traced in LangSmith:

* Analyst → Writer → Editor → Moderation flow
* Retrieved documents (RAG)
* Gemini calls per node
* Evaluation metrics (Ragas traces)

View traces at:

```
https://smith.langchain.com
```

---

# 🔄 Pipeline Flow Summary

```
User Query
   ↓
Analyst (RAG + Embeddings)
   ↓
Writer (Report Generation)
   ↓
Editor (Fact-check + refine)
   ↓
Moderation (Safety check)
   ↓
Final Insight Report
```

---

# 🧪 Key Features

* Agentic multi-step reasoning pipeline
* RAG over chat logs (ChromaDB)
* Structured insight report generation
* Safety filtering with LLM moderation
* Evaluation with Ragas metrics
* Full traceability via LangSmith
* Interactive Streamlit UI

---