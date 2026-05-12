# 🧠 SHL Conversational Assessment Agent

A deterministic Retrieval-Augmented Generation (RAG) microservice designed to navigate the SHL Assessment Catalog through multi-turn conversational search and recommendation.

The system accepts conversational hiring requirements, retrieves grounded SHL assessments using a hybrid retrieval pipeline, and returns evaluator-safe recommendations with deterministic schema enforcement.

Built as part of the SHL AI Intern Assessment.

---

# 🚀 Features

- Multi-turn conversational recommendation flow
- Clarification-aware dialogue handling
- Hybrid semantic + lexical retrieval
- Deterministic JSON outputs
- Hallucination-resistant recommendation mapping
- ChromaDB vector search
- Offline catalog enrichment pipeline
- FastAPI REST API
- Dockerized deployment
- Hugging Face Spaces compatible

---

# 🏗️ Architecture Overview

## 1. Two-Pass Conversational Routing

The system uses a two-stage conversational pipeline:

### Pass 1 — Intent Analysis
A lightweight LLM extracts:
- conversational intent
- cumulative hiring constraints
- dense retrieval query

This reduces conversational noise and preserves earlier user constraints across refinements.

### Pass 2 — Grounded Recommendation Generation
Retrieved assessments are injected into a constrained generation prompt with:
- strict JSON formatting
- deterministic decoding (`temperature=0.0`)
- ID-only recommendation selection

---

## 2. Hybrid Retrieval Pipeline

The retrieval engine combines:

- **Semantic Retrieval**
  - ChromaDB
  - `all-MiniLM-L6-v2` embeddings

- **Lexical Reranking**
  - NLTK Porter Stemmer
  - exact keyword overlap scoring

This hybrid setup improved retrieval grounding compared to embedding-only retrieval.

---

## 3. Offline Catalog Enrichment

Initial testing revealed taxonomy mismatches between conversational queries and formal SHL catalog descriptions.

Example mismatches:
- "Rust engineer"
- "Excel admin"
- "HIPAA healthcare admin"

To improve retrieval alignment, the catalog was enriched offline using an LLM-assisted metadata extraction pipeline.

Generated enrichment tags include:
- `technical_skills`
- `target_roles`

These tags are appended as hidden retrieval context before indexing into ChromaDB.

---

## 4. Deterministic Recommendation Mapping

The LLM never generates URLs directly.

Instead:
1. Retrieved assessments are assigned temporary integer IDs.
2. The LLM selects IDs only.
3. Backend code maps IDs back to canonical SHL metadata.

This prevents:
- hallucinated URLs
- invalid catalog entries
- malformed recommendation outputs

---

# 📡 API Reference

## `GET /health`

Health check endpoint.

### Response

```json
{
  "status": "ok"
}
```

---

## `POST /chat`

Processes conversational hiring requirements and returns grounded SHL assessment recommendations.

### Request Example

```json
{
  "messages": [
    {
      "role": "user",
      "content": "I need assessments for a Java backend developer."
    },
    {
      "role": "assistant",
      "content": "What seniority level are you hiring for?"
    },
    {
      "role": "user",
      "content": "Mid-level with stakeholder communication skills."
    }
  ]
}
```

---

# 🛠️ Tech Stack

## Backend
- FastAPI
- Uvicorn
- Pydantic

## Retrieval
- ChromaDB
- SentenceTransformers
- NLTK

## Embeddings
- `all-MiniLM-L6-v2`

## LLM Inference
- Groq API
- `llama-3.1-8b-instant`

## Deployment
- Docker
- Hugging Face Spaces

---

# 📂 Project Structure

```text
.
├── main.py
├── requirements.txt
├── Dockerfile
├── enriched_catalog.json
├── chroma_db/
└── README.md
```

---

# ⚙️ Local Development

## 1. Clone Repository

```bash
git clone https://github.com/yourusername/shl-assessment-agent.git
cd shl-assessment-agent
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Set Environment Variable

### Windows (Git Bash)

```bash
export GROQ_API_KEY="your_api_key"
```

### Windows (CMD)

```cmd
set GROQ_API_KEY=your_api_key
```

---

## 4. Run FastAPI Server

```bash
uvicorn main:app --host 0.0.0.0 --port 7860
```

---

# 🐳 Docker

## Build

```bash
docker build -t shl-agent .
```

## Run

```bash
docker run -p 7860:7860 shl-agent
```

---

# 📈 Evaluation

A custom evaluator was built to measure:

- Recall@10
- schema compliance
- hallucination rate
- recommendation grounding
- conversational behavior constraints

The evaluator simulates multi-turn SHL-style hiring conversations and validates:
- valid catalog URLs only
- turn limits
- recommendation array bounds
- deterministic outputs

---

# 🤖 AI-Assisted Development

Gemini and ChatGPT were used as collaborative pair-programming assistants for:
- prompt refinement
- debugging
- evaluator design discussions
- deployment troubleshooting
- retrieval experimentation
- boilerplate scaffolding

All architectural integration, evaluation decisions, and iterative testing were manually validated throughout development.

---

# 👨‍💻 Author

Developed by **Teja Karri** for the SHL AI Intern Assessment.
