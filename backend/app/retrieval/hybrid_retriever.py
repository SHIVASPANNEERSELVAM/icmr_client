"""Hybrid Knowledge Graph + Vector Retrieval Engine with abstention."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from app.config import settings
from app.extraction.entity_extractor import ClinicalEntityExtractor, normalize_entity_name
from app.graph.graph_manager import GraphManager
from app.ingestion.pdf_extractor import ExtractedPassage
from app.retrieval.vector_store import FAISSVectorStore


class RetrievedEvidence(BaseModel):
    passage_id: str
    doc_id: str
    doc_title: str
    official_url: str
    specialty: str
    page_number: int
    section_title: str
    passage_text: str
    hybrid_score: float
    vector_score: float = 0.0
    graph_score: float = 0.0
    entity_score: float = 0.0
    title_boost: float = 0.0
    matched_entities: List[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    query: str
    query_entities: List[Dict[str, str]] = Field(default_factory=list)
    population_detected: str = "unspecified"
    evidences: List[RetrievedEvidence] = Field(default_factory=list)
    abstained: bool = False
    abstention_reason: Optional[str] = None


def detect_population(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("neonate", "neonatal", "newborn")):
        return "neonatal"
    if any(k in low for k in ("paediatric", "pediatric", "child", "children", "infant")):
        return "paediatric"
    if any(k in low for k in ("pregnant", "pregnancy", "gestational", "postpartum", "maternal")):
        return "maternal"
    if any(k in low for k in ("adult", "elderly", "geriatric")):
        return "adult"
    return "unspecified"


class HybridRetriever:
    """Combines Neo4j/Local Knowledge Graph traversal with FAISS vector similarity."""

    def __init__(
        self,
        graph_manager: Optional[GraphManager] = None,
        vector_store: Optional[FAISSVectorStore] = None,
    ) -> None:
        self.graph_manager = graph_manager or GraphManager()
        self.vector_store = vector_store or FAISSVectorStore()
        self.extractor = ClinicalEntityExtractor()

    def retrieve(self, query: str, top_k: int = settings.TOP_K_RETRIEVAL) -> RetrievalResult:
        dummy_passage = ExtractedPassage(
            passage_id="query",
            doc_id="query",
            doc_title="query",
            official_url="",
            specialty="General",
            page_number=1,
            section_title="Query",
            passage_text=query,
            extraction_timestamp="",
            doc_version="1.0",
            doc_sha256="",
        )
        q_entities = self.extractor.extract_passage_entities(dummy_passage)
        entity_ids = [e.node_id for e in q_entities]
        disease_names: Set[str] = {e.canonical_name for e in q_entities if e.label == "Disease"}
        all_entity_names: Set[str] = {e.canonical_name for e in q_entities}
        pop_query = detect_population(query)

        # A. Graph retrieval
        graph_hits: Dict[str, Dict[str, Any]] = {}
        try:
            store = self.graph_manager.get_store()
            for item in store.retrieve_passages_by_entities(entity_ids, limit=25):
                graph_hits[item["passage_id"]] = item
        except Exception:
            pass

        # B. Vector retrieval
        vector_hits: Dict[str, Dict[str, Any]] = {}
        for item in self.vector_store.search(query, top_k=25):
            vector_hits[item["passage_id"]] = item

        # Merge candidates
        all_ids = set(graph_hits.keys()) | set(vector_hits.keys())
        if not all_ids:
            return RetrievalResult(
                query=query,
                query_entities=[{"label": e.label, "name": e.name, "node_id": e.node_id} for e in q_entities],
                population_detected=pop_query,
                evidences=[],
                abstained=True,
                abstention_reason="No indexed ICMR guideline passages are available or matched the query.",
            )

        query_tokens = {
            w for w in re.findall(r"[a-z0-9]{3,}", query.lower())
            if w not in {"what", "when", "how", "the", "and", "for", "with", "are", "is", "icmr", "guideline", "treatment", "management"}
        }

        ranked: List[RetrievedEvidence] = []
        max_graph_count = max((g.get("graph_match_count", 1) for g in graph_hits.values()), default=1)

        for pid in all_ids:
            g_item = graph_hits.get(pid, {})
            v_item = vector_hits.get(pid, {})
            base = v_item or g_item

            v_score = float(v_item.get("vector_score", 0.0))
            g_count = int(g_item.get("graph_match_count", 0))
            g_score = (g_count / max_graph_count) if g_count > 0 else 0.0

            doc_title = str(base.get("doc_title", ""))
            title_low = doc_title.lower()
            text_low = str(base.get("passage_text", "")).lower()

            # Entity overlap score
            matched_in_text = [n for n in all_entity_names if n in text_low or n in title_low]
            e_score = (len(matched_in_text) / len(all_entity_names)) if all_entity_names else 0.0

            # Disease-specific guideline title boost (prevents general/omnibus guidelines from outranking specific ones)
            title_boost = 0.0
            if disease_names:
                for d in disease_names:
                    if d in title_low:
                        title_boost = 1.0
                        break
            if title_boost == 0.0 and query_tokens:
                overlap = sum(1 for tok in query_tokens if tok in title_low)
                title_boost = min(0.85, overlap / max(1, min(4, len(query_tokens))))

            # Penalize compiled multi-disease omnibus volumes slightly so specific STWs rank higher
            is_omnibus = bool(
                re.search(r"\b(all|vol\s*\d+|manual|compendium)\b", title_low)
            )
            omnibus_penalty = 0.12 if is_omnibus else 0.0

            # Population match
            pop_passage = detect_population(f"{doc_title} {text_low}")
            pop_boost = 1.0 if (pop_query != "unspecified" and pop_query == pop_passage) else 0.0

            hybrid_score = max(
                0.0,
                0.40 * v_score
                + 0.25 * e_score
                + 0.15 * g_score
                + 0.18 * title_boost
                + 0.05 * pop_boost
                - omnibus_penalty,
            )

            ranked.append(
                RetrievedEvidence(
                    passage_id=pid,
                    doc_id=str(base.get("doc_id", "")),
                    doc_title=doc_title,
                    official_url=str(base.get("official_url", "")),
                    specialty=str(base.get("specialty", "General")),
                    page_number=int(base.get("page_number", 1)),
                    section_title=str(base.get("section_title", "")),
                    passage_text=str(base.get("passage_text", "")),
                    hybrid_score=round(hybrid_score, 4),
                    vector_score=round(v_score, 4),
                    graph_score=round(g_score, 4),
                    entity_score=round(e_score, 4),
                    title_boost=round(title_boost, 4),
                    matched_entities=g_item.get("matched_entities") or matched_in_text,
                )
            )

        ranked.sort(key=lambda x: (x.hybrid_score, x.title_boost, x.vector_score), reverse=True)

        # Deduplicate identical passage texts & diversify across documents (max 2 per doc_id)
        seen_texts: Set[str] = set()
        doc_counts: Dict[str, int] = {}
        diversified: List[RetrievedEvidence] = []
        overflow: List[RetrievedEvidence] = []

        for item in ranked:
            if item.hybrid_score < settings.MIN_RELEVANCE_THRESHOLD:
                continue
            sig = re.sub(r"\s+", " ", item.passage_text.strip().lower())[:240]
            if sig in seen_texts:
                continue
            seen_texts.add(sig)

            if doc_counts.get(item.doc_id, 0) < 2:
                doc_counts[item.doc_id] = doc_counts.get(item.doc_id, 0) + 1
                diversified.append(item)
            else:
                overflow.append(item)

        filtered = (diversified + overflow)[:top_k]

        if not filtered or ranked[0].hybrid_score < settings.ABSTENTION_THRESHOLD:
            return RetrievalResult(
                query=query,
                query_entities=[{"label": e.label, "name": e.name, "node_id": e.node_id} for e in q_entities],
                population_detected=pop_query,
                evidences=filtered,
                abstained=True,
                abstention_reason=(
                    f"Top retrieved passage relevance ({ranked[0].hybrid_score:.3f}) is below "
                    f"the configured abstention threshold ({settings.ABSTENTION_THRESHOLD:.2f})."
                ),
            )

        return RetrievalResult(
            query=query,
            query_entities=[{"label": e.label, "name": e.name, "node_id": e.node_id} for e in q_entities],
            population_detected=pop_query,
            evidences=filtered,
            abstained=False,
        )
