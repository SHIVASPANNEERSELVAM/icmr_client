"""Unified Knowledge Graph manager with Neo4j primary and persistent local fallback."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.extraction.entity_extractor import ClinicalEntityExtractor, DocumentExtractionResult
from app.graph.local_graph_store import LocalGraphStore
from app.graph.neo4j_store import Neo4jGraphStore
from app.graph.schema import REQUIRED_NODE_THRESHOLD
from app.ingestion.manifest import DocumentManifest
from app.ingestion.pdf_extractor import ExtractedDocument
from app.logging_config import logger


class GraphManager:
    """Orchestrates Knowledge Graph construction, querying, and statistics reporting."""

    def __init__(self) -> None:
        self.neo4j = Neo4jGraphStore()
        self.local = LocalGraphStore()
        self._store = None

    def get_store(self):
        if self.neo4j.is_connected():
            self._store = self.neo4j
            return self._store
        if settings.GRAPH_FALLBACK_ENABLED:
            self._store = self.local
            return self._store
        raise RuntimeError("Neo4j is unreachable and GRAPH_FALLBACK_ENABLED is false.")

    def is_neo4j_connected(self) -> bool:
        return self.neo4j.is_connected()

    def build_graph_from_processed(self, rebuild: bool = False) -> Dict[str, Any]:
        """Build or incrementally update the Knowledge Graph from processed document JSONs."""
        store = self.get_store()
        store.ensure_schema()
        if rebuild:
            store.clear_graph()

        manifest = DocumentManifest()
        valid_processed_ids = {d.doc_id for d in manifest.list_all() if d.status == "processed"}
        extractor = ClinicalEntityExtractor()
        processed_files = sorted(settings.PROCESSED_DIR.glob("icmr_*.json"))

        nodes_by_label: Dict[str, Dict[str, Dict[str, Any]]] = {}
        rels_by_type: Dict[str, Dict[tuple, Dict[str, Any]]] = {}
        all_node_ids: set[str] = set()

        def add_node(label: str, props: Dict[str, Any]) -> None:
            nodes_by_label.setdefault(label, {})[props["node_id"]] = props
            all_node_ids.add(props["node_id"])

        def add_rel(rel_type: str, source_id: str, target_id: str, props: Optional[Dict[str, Any]] = None) -> None:
            rels_by_type.setdefault(rel_type, {})[(source_id, target_id)] = {
                "source_id": source_id,
                "target_id": target_id,
                "props": props or {},
            }

        docs_ingested = 0
        for pfile in processed_files:
            try:
                ext_doc = ExtractedDocument.model_validate_json(pfile.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load processed doc %s: %s", pfile.name, exc)
                continue
            if valid_processed_ids and ext_doc.doc_id not in valid_processed_ids:
                continue

            docs_ingested += 1
            spec_id = f"specialty:{ext_doc.specialty.lower().replace(' ', '_')}"

            add_node(
                "GuidelineDocument",
                {
                    "node_id": ext_doc.doc_id,
                    "title": ext_doc.title,
                    "name": ext_doc.title,
                    "canonical_name": ext_doc.title.lower(),
                    "specialty": ext_doc.specialty,
                    "official_url": ext_doc.official_url,
                    "sha256": ext_doc.sha256,
                    "version": ext_doc.version,
                    "page_count": ext_doc.page_count,
                },
            )
            add_node(
                "Specialty",
                {
                    "node_id": spec_id,
                    "name": ext_doc.specialty,
                    "canonical_name": ext_doc.specialty.lower(),
                },
            )
            add_rel("BELONGS_TO_SPECIALTY", ext_doc.doc_id, spec_id)

            res: DocumentExtractionResult = extractor.extract_document(ext_doc)
            add_node(
                "ClinicalPathway",
                {
                    "node_id": res.pathway_id,
                    "name": res.pathway_name,
                    "canonical_name": res.pathway_name.lower(),
                    "doc_id": ext_doc.doc_id,
                },
            )
            add_rel("DERIVED_FROM", res.pathway_id, ext_doc.doc_id)

            seen_sections: Dict[str, str] = {}
            for page in ext_doc.pages:
                add_node(
                    "DocumentPage",
                    {
                        "node_id": page.page_id,
                        "name": f"{ext_doc.title} - Page {page.page_number}",
                        "canonical_name": f"{ext_doc.doc_id} page {page.page_number}",
                        "doc_id": ext_doc.doc_id,
                        "page_number": page.page_number,
                    },
                )
                add_rel("HAS_PAGE", ext_doc.doc_id, page.page_id)

                for passage in page.passages:
                    sec_key = passage.section_title.strip() or f"Page {page.page_number}"
                    if sec_key not in seen_sections:
                        sec_hash = hashlib.sha1(f"{ext_doc.doc_id}:{sec_key}".encode()).hexdigest()[:10]
                        sec_id = f"section:{ext_doc.doc_id}_{sec_hash}"
                        seen_sections[sec_key] = sec_id
                        add_node(
                            "DocumentSection",
                            {
                                "node_id": sec_id,
                                "name": sec_key,
                                "canonical_name": sec_key.lower(),
                                "doc_id": ext_doc.doc_id,
                            },
                        )
                        add_rel("HAS_SECTION", ext_doc.doc_id, sec_id)

                    add_node(
                        "GuidelinePassage",
                        {
                            "node_id": passage.passage_id,
                            "name": f"{ext_doc.title} (p.{passage.page_number})",
                            "canonical_name": passage.section_title.lower(),
                            "doc_id": passage.doc_id,
                            "doc_title": passage.doc_title,
                            "official_url": passage.official_url,
                            "specialty": passage.specialty,
                            "page_number": passage.page_number,
                            "section_title": passage.section_title,
                            "passage_text": passage.passage_text,
                            "extraction_timestamp": passage.extraction_timestamp,
                            "doc_version": passage.doc_version,
                            "doc_sha256": passage.doc_sha256,
                        },
                    )
                    add_rel("HAS_PASSAGE", page.page_id, passage.passage_id)
                    add_rel("DERIVED_FROM", passage.passage_id, ext_doc.doc_id)

            for ent in res.entities:
                add_node(
                    ent.label,
                    {
                        "node_id": ent.node_id,
                        "name": ent.name,
                        "canonical_name": ent.canonical_name,
                    },
                )

            for step in res.clinical_steps:
                add_node(
                    "ClinicalStep",
                    {
                        "node_id": step.step_id,
                        "name": f"Step {step.step_number}",
                        "canonical_name": step.description[:80].lower(),
                        "step_number": step.step_number,
                        "description": step.description,
                        "doc_id": step.doc_id,
                        "page_number": step.page_number,
                    },
                )
                add_rel("HAS_CLINICAL_STEP", step.pathway_id, step.step_id)
                add_rel("DERIVED_FROM", step.step_id, step.passage_id)

            for rel in res.relationships:
                add_rel(
                    rel.rel_type,
                    rel.source_id,
                    rel.target_id,
                    {"doc_id": rel.doc_id, "page_number": rel.page_number},
                )

        # Batch insert nodes first, then validated relationships (no dangling edges)
        for label, node_map in nodes_by_label.items():
            store.upsert_nodes_batch(label, list(node_map.values()))

        for rel_type, rel_map in rels_by_type.items():
            valid_rels = [
                r for r in rel_map.values()
                if r["source_id"] in all_node_ids and r["target_id"] in all_node_ids
            ]
            if valid_rels:
                store.upsert_relationships_batch(rel_type, valid_rels)

        stats = self.get_full_statistics(manifest=manifest)
        report_path = settings.PROCESSED_DIR / "graph_statistics.json"
        report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        logger.info(
            "Knowledge Graph build complete (%s): %d nodes, %d relationships",
            stats["backend"],
            stats["total_nodes"],
            stats["total_relationships"],
        )
        return stats

    def get_full_statistics(self, manifest: Optional[DocumentManifest] = None) -> Dict[str, Any]:
        store = self.get_store()
        raw_stats = store.get_statistics()
        manifest = manifest or DocumentManifest()
        docs = manifest.list_all()

        processed_docs = sum(1 for d in docs if d.status == "processed")
        failed_docs = sum(1 for d in docs if d.status in {"failed", "corrupted"})
        total_nodes = raw_stats.get("total_nodes", 0)
        achieved = total_nodes >= REQUIRED_NODE_THRESHOLD
        shortfall = max(0, REQUIRED_NODE_THRESHOLD - total_nodes)

        return {
            **raw_stats,
            "neo4j_connected": self.is_neo4j_connected(),
            "processed_documents": processed_docs,
            "failed_documents": failed_docs,
            "total_manifest_documents": len(docs),
            "source_grounded_passages": raw_stats.get("node_counts_by_type", {}).get("GuidelinePassage", 0),
            "required_node_threshold": REQUIRED_NODE_THRESHOLD,
            "threshold_achieved": achieved,
            "node_shortfall": shortfall,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
