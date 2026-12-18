"""FastAPI REST API endpoints for ICMR Clinical KG QA System."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from pydantic import BaseModel, Field

from app.config import settings
from app.evaluation.evaluator import run_evaluation
from app.graph.graph_manager import GraphManager
from app.ingestion.downloader import ICMRDownloader
from app.ingestion.manifest import DocumentManifest
from app.ingestion.pdf_extractor import PDFExtractor
from app.logging_config import logger
from app.qa.answer_generator import ClinicalAnswerGenerator, ClinicalAnswerResponse, check_ollama_status
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import FAISSVectorStore

router = APIRouter(prefix="/api", tags=["icmr-clinical-kg"])

_graph_manager = GraphManager()
_vector_store = FAISSVectorStore()
_retriever = HybridRetriever(graph_manager=_graph_manager, vector_store=_vector_store)
_qa_generator = ClinicalAnswerGenerator(retriever=_retriever)

_ingestion_lock = threading.Lock()
_ingestion_state: Dict[str, Any] = {
    "running": False,
    "last_run": None,
    "last_result": None,
    "last_error": None,
}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=10)


class IngestionStartRequest(BaseModel):
    max_pdfs: Optional[int] = Field(default=None, ge=1, le=500)
    reprocess: bool = False


def _run_full_ingestion_pipeline(max_pdfs: Optional[int] = None, reprocess: bool = False) -> None:
    _ingestion_state["running"] = True
    _ingestion_state["last_error"] = None
    try:
        manifest = DocumentManifest()
        downloader = ICMRDownloader(manifest=manifest)
        dl_res = downloader.download_all(max_pdfs=max_pdfs)

        extractor = PDFExtractor(manifest=manifest)
        ext_res = extractor.extract_all_pending(reprocess=reprocess)

        graph_res = _graph_manager.build_graph_from_processed(rebuild=reprocess)
        idx_res = _vector_store.build_from_processed()

        _ingestion_state["last_result"] = {
            "download": dl_res,
            "extraction": ext_res,
            "graph": {
                "total_nodes": graph_res.get("total_nodes", 0),
                "total_relationships": graph_res.get("total_relationships", 0),
                "threshold_achieved": graph_res.get("threshold_achieved", False),
            },
            "index": idx_res,
        }
        _ingestion_state["last_run"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        logger.exception("Ingestion pipeline failed")
        _ingestion_state["last_error"] = str(exc)
    finally:
        _ingestion_state["running"] = False


@router.get("/health")
def get_health() -> Dict[str, Any]:
    neo4j_ok = _graph_manager.is_neo4j_connected()
    ollama = check_ollama_status()
    return {
        "status": "ok",
        "neo4j_connected": neo4j_ok,
        "graph_backend": "neo4j" if neo4j_ok else "local_sqlite_fallback",
        "vector_index_ready": _vector_store.is_ready(),
        "ollama": ollama,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/stats")
def get_stats() -> Dict[str, Any]:
    manifest = DocumentManifest()
    docs = manifest.list_all()
    graph_stats = _graph_manager.get_full_statistics(manifest=manifest)
    ollama = check_ollama_status()
    return {
        "graph": graph_stats,
        "documents": {
            "total": len(docs),
            "processed": sum(1 for d in docs if d.status == "processed"),
            "downloaded": sum(1 for d in docs if d.status == "downloaded"),
            "failed": sum(1 for d in docs if d.status in {"failed", "corrupted"}),
            "duplicates": sum(1 for d in docs if d.status == "duplicate"),
        },
        "vector_index": {
            "ready": _vector_store.is_ready(),
            "indexed_passages": len(_vector_store.passages),
            "embedding_backend": _vector_store.embedder._active_backend,
        },
        "llm": ollama,
        "last_ingestion_time": _ingestion_state.get("last_run") or graph_stats.get("generated_at"),
        "ingestion_running": _ingestion_state["running"],
    }


@router.get("/documents")
def get_documents() -> Dict[str, Any]:
    manifest = DocumentManifest()
    docs = [d.model_dump() for d in manifest.list_all()]
    return {"total": len(docs), "documents": docs}


@router.get("/graph/statistics")
def get_graph_statistics() -> Dict[str, Any]:
    return _graph_manager.get_full_statistics()


@router.get("/graph/search")
def search_graph(
    q: str = Query(..., min_length=1),
    label: Optional[str] = Query(default=None),
    limit: int = Query(default=25, ge=1, le=100),
) -> Dict[str, Any]:
    store = _graph_manager.get_store()
    nodes = store.search_nodes(query=q, label=label, limit=limit)
    return {"query": q, "count": len(nodes), "nodes": nodes}


@router.get("/graph/neighbors/{node_id:path}")
def get_graph_neighbors(
    node_id: str,
    limit: int = Query(default=50, ge=1, le=200),
) -> Dict[str, Any]:
    store = _graph_manager.get_store()
    res = store.get_neighbors(node_id=node_id, limit=limit)
    if res["center"] is None:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found")
    return res


@router.post("/ingestion/start")
def start_ingestion(
    background_tasks: BackgroundTasks,
    req: IngestionStartRequest = IngestionStartRequest(),
) -> Dict[str, Any]:
    with _ingestion_lock:
        if _ingestion_state["running"]:
            return {"status": "already_running", "message": "Ingestion is already in progress."}
        _ingestion_state["running"] = True
    background_tasks.add_task(_run_full_ingestion_pipeline, req.max_pdfs, req.reprocess)
    return {"status": "started", "message": "Official ICMR ingestion pipeline started in background."}


@router.post("/ingestion/rebuild")
def rebuild_graph_and_extraction() -> Dict[str, Any]:
    manifest = DocumentManifest()
    extractor = PDFExtractor(manifest=manifest)
    ext_res = extractor.extract_all_pending(reprocess=True)
    graph_res = _graph_manager.build_graph_from_processed(rebuild=True)
    return {"status": "rebuilt", "extraction": ext_res, "graph": graph_res}


@router.post("/index/rebuild")
def rebuild_vector_index() -> Dict[str, Any]:
    res = _vector_store.build_from_processed()
    return {"status": "rebuilt", "index": res}


@router.post("/ask", response_model=ClinicalAnswerResponse)
def ask_clinical_question(req: AskRequest) -> ClinicalAnswerResponse:
    return _qa_generator.answer(req.question, top_k=req.top_k)


@router.get("/evaluation/results")
def get_evaluation_results() -> Dict[str, Any]:
    eval_path = settings.PROCESSED_DIR / "evaluation_results.json"
    if not eval_path.exists():
        return {"status": "not_run", "message": "Evaluation has not been executed yet."}
    return json.loads(eval_path.read_text(encoding="utf-8"))


@router.post("/evaluation/run")
def trigger_evaluation() -> Dict[str, Any]:
    return run_evaluation(qa_generator=_qa_generator)


@router.get("/ingestion/logs")
def get_ingestion_logs(lines: int = Query(default=150, ge=10, le=1000)) -> Dict[str, Any]:
    log_file = settings.DATA_DIR / "logs" / "icmr_kg_qa.log"
    if not log_file.exists():
        return {"logs": [], "ingestion_state": _ingestion_state}
    all_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    return {
        "logs": all_lines[-lines:],
        "ingestion_state": _ingestion_state,
    }
