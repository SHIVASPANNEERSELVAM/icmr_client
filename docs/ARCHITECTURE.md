# System Architecture & Neo4j Schema

## Pipeline Flow

```
Official ICMR Websites (stw.icmr.org.in, icmr.gov.in)
  -> ICMRDownloader (retry, SHA-256 dedup, manifest.json)
  -> PDFExtractor (PyMuPDF page-by-page + pdfplumber tables + Tesseract OCR fallback)
  -> ClinicalEntityExtractor (spaCy PhraseMatcher + clinical workflow rules)
  -> GraphManager (Neo4j batch MERGE or SQLite LocalGraphStore fallback)
  -> FAISSVectorStore (all-MiniLM-L6-v2 / Ollama nomic-embed-text / TF-IDF+SVD)
  -> HybridRetriever (Graph traversal + Vector similarity + Title/Population ranking + Abstention)
  -> ClinicalAnswerGenerator (Ollama qwen2.5:3b or Extractive Grounded Fallback)
  -> FastAPI (/api/*) -> React + Vite + Tailwind Dashboard
```

## Neo4j Cypher Schema
- **19 Node Labels**: `GuidelineDocument`, `ClinicalConcept`, `Disease`, `Symptom`, `ClinicalSign`, `Investigation`, `LaboratoryTest`, `Medication`, `Treatment`, `Procedure`, `Specialty`, `ClinicalPathway`, `ClinicalStep`, `Contraindication`, `RiskFactor`, `PatientPopulation`, `DocumentSection`, `DocumentPage`, `GuidelinePassage`.
- **17 Relationship Types**: `HAS_SYMPTOM`, `HAS_SIGN`, `REQUIRES_INVESTIGATION`, `HAS_DIAGNOSIS`, `MANAGED_BY`, `TREATED_WITH`, `HAS_PROCEDURE`, `BELONGS_TO_SPECIALTY`, `HAS_CLINICAL_STEP`, `HAS_CONTRAINDICATION`, `APPLIES_TO`, `HAS_SECTION`, `HAS_PAGE`, `HAS_PASSAGE`, `MENTIONS`, `DERIVED_FROM`, `RELATED_TO`.
