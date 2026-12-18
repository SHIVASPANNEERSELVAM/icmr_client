# ICMR Clinical Knowledge Graph-based Clinical Question Answering System

A locally runnable clinical research and evaluation prototype grounded in official **Indian Council of Medical Research (ICMR) Standard Treatment Workflows (STWs)** and clinical guidelines.

> **Research & Educational Evaluation Notice:** This system is a research and evaluation prototype, **not** a medical diagnostic system and is not a replacement for professional medical judgement.

---

## System Overview

1. **Official ICMR STW Ingestion (`backend/app/ingestion/`)**
   - Discovers and downloads official PDFs from `https://stw.icmr.org.in/`, `https://www.icmr.gov.in/standard-treatment-workflows-stws`, and `https://www.icmr.gov.in/` with retry logic, SHA-256 deduplication, and non-clinical URL filtering (`downloader.py`).
   - Maintains `backend/data/processed/manifest.json` tracking document URLs, SHA-256 hashes, page counts, and failures (`manifest.py`).
   - Extracts layout-aware text (`PyMuPDF` blocks), structured tables (`pdfplumber`), and Tesseract OCR fallback (`pytesseract`) while preserving exact page numbers (`pdf_extractor.py`).

2. **Clinical Entity & Relationship Extraction (`backend/app/extraction/`)**
   - Uses spaCy `PhraseMatcher`, curated clinical dictionaries (`medical_dictionaries.py`), sentence-level co-occurrence, clause-scoped negation/contraindication detection, and multi-line bullet reconstruction (`entity_extractor.py`).
   - Extracts **19 node types** (`GuidelineDocument`, `Disease`, `Symptom`, `ClinicalSign`, `Investigation`, `LaboratoryTest`, `Medication`, `Treatment`, `Procedure`, `Specialty`, `ClinicalPathway`, `ClinicalStep`, `Contraindication`, `RiskFactor`, `PatientPopulation`, `ClinicalConcept`, `DocumentSection`, `DocumentPage`, `GuidelinePassage`) and **17 relationship types**.

3. **Neo4j Knowledge Graph with Persistent SQLite Fallback (`backend/app/graph/`)**
   - Connects to Neo4j Community Edition (`bolt://localhost:7687`) with uniqueness constraints, indexes, and batch `UNWIND ... MERGE` ingestion (`neo4j_store.py`, `schema.py`).
   - Automatically falls back to a persistent SQLite graph store (`backend/data/indexes/local_kg.db`) when Neo4j is unavailable (`local_graph_store.py`, `graph_manager.py`).
   - Verified database state: **68,976 nodes**, **161,792 relationships**, **0 orphan nodes**, **0 dangling edges**, **12,934 source-grounded passages** (exceeding the 14,001-node threshold).

4. **FAISS Vector Store & Hybrid Retrieval (`backend/app/retrieval/`)**
   - `FAISSVectorStore` (`vector_store.py`) indexes **12,934** passages using `sentence-transformers/all-MiniLM-L6-v2` (384-d) or Ollama `nomic-embed-text` (with TF-IDF+SVD offline fallback), atomic index writes, and incremental vector reuse.
   - `HybridRetriever` (`hybrid_retriever.py`) combines Knowledge Graph traversal, FAISS cosine similarity, disease-specific title boosting, omnibus-volume de-prioritization, duplicate passage suppression, document diversification (`max 2 per doc_id`), and configurable abstention.

5. **Evidence-Grounded Clinical Q&A (`backend/app/qa/`)**
   - Uses local Ollama (`qwen2.5:3b`) when running, or a transparent `extractive_grounded_fallback` when Ollama is offline (`answer_generator.py`).
   - Includes `validate_answer_claims()` for negation/contraindication polarity checks, adult/paediatric/neonatal population consistency, numeric/dosage preservation, manual-review gating, and `citation_metadata_valid` vs `citation_content_verified` verification.

6. **Clinical Research Dashboard (`frontend/`)**
   - React + TypeScript + Vite + Tailwind CSS + Recharts + Lucide icons.
   - Six responsive pages: **Dashboard**, **Clinical Q&A**, **Knowledge Graph Explorer**, **Guideline Library**, **Ingestion Center**, and **Evaluation Center**.

---

## Verified Evaluation & Test Results

- **Full Evaluation (38 questions: 34 ICMR-grounded + 4 abstention)**:
  - Hit@5: `0.8529` | Recall@5: `0.8529` | MRR: `0.8309` | Top-1: `0.8235` | Citation Coverage: `0.9412` | Unsupported Claim Rate: `0.0000` | Abstention Correctness: `1.0000`
- **Separate Development (19 Q) / Held-Out (19 Q) Evaluation**:
  - Dev: Hit@5 `0.8824`, Precision@5 `0.3941`, MRR `0.8824`, Abstention `1.0000`
  - Held-Out: Hit@5 `0.8235`, Precision@5 `0.3059`, MRR `0.7794`, Abstention `1.0000`
- **Backend Automated Tests (`pytest -v`)**: **17 passed, 0 failed**
- **Frontend Production Build (`npm run build`)**: **Passed** (`tsc -b && vite build`, 0 errors)

---

## Windows Installation & Running Locally

### 1. Clone & Environment Setup
```powershell
git clone https://github.com/SHIVASPANNEERSELVAM/icmr_client.git
cd icmr_client\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r ..\requirements.txt
copy ..\.env.example ..\.env
```

### 2. Optional Local Services (Neo4j & Ollama)
- **Neo4j Community Edition**: Start Neo4j on `bolt://localhost:7687` and configure `NEO4J_USER` / `NEO4J_PASSWORD` in `.env`. If Neo4j is not running, the SQLite fallback activates automatically.
- **Ollama**:
  ```powershell
  ollama pull qwen2.5:3b
  ollama pull nomic-embed-text
  ```
  If Ollama is not running, `all-MiniLM-L6-v2` + `extractive_grounded_fallback` activates automatically.

### 3. Ingest Official ICMR STWs & Build Indexes
```powershell
cd backend
.\.venv\Scripts\python.exe scripts\run_ingestion.py
.\.venv\Scripts\python.exe scripts\run_evaluation.py
```

### 4. Start Backend & Frontend
```powershell
# Terminal 1 — FastAPI Backend
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Frontend
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Open **http://127.0.0.1:5173/** in your browser (API docs at **http://127.0.0.1:8000/docs**).

### 5. Run Tests
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Project Structure
```text
icmr-clinical-kg/
  audit/               # Phase-by-phase & final research validation reports
  backend/
    app/
      api/             # FastAPI REST endpoints
      evaluation/      # Retrieval & QA evaluation pipeline
      extraction/      # spaCy PhraseMatcher, negation, & ClinicalStep classifier
      graph/           # Neo4j driver, Cypher schema, & SQLite fallback
      ingestion/       # Official ICMR downloader, manifest, & PDF/OCR extractor
      qa/              # Ollama/extractive answer generator & claim validator
      retrieval/       # FAISS vector store & hybrid retriever
    scripts/           # CLI ingestion, evaluation, & audit scripts
    tests/             # Pytest unit & integration tests (17 tests)
  docs/                # Architecture documentation
  evaluation/          # Verified dev, held-out, & manual QA test sets
  frontend/            # React + TypeScript + Tailwind dashboard
  .env.example
  requirements.txt
  README.md
```
