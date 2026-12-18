"""Persistent SQLite-backed Knowledge Graph fallback when Neo4j is unreachable."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings
from app.graph.schema import NODE_LABELS, RELATIONSHIP_TYPES


class LocalGraphStore:
    """SQLite-backed graph store mirroring Neo4jGraphStore's interface."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (settings.INDEX_DIR / "local_kg.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    name TEXT DEFAULT '',
                    canonical_name TEXT DEFAULT '',
                    props_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS relationships (
                    source_id TEXT NOT NULL,
                    rel_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    props_json TEXT NOT NULL,
                    PRIMARY KEY (source_id, rel_type, target_id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_label ON nodes(label)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_canon ON nodes(canonical_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rels_src ON relationships(source_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rels_tgt ON relationships(target_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_rels_type ON relationships(rel_type)")

    def is_connected(self) -> bool:
        return True

    def ensure_schema(self) -> None:
        self._init_db()

    def clear_graph(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM relationships")
            conn.execute("DELETE FROM nodes")

    def upsert_nodes_batch(self, label: str, rows: List[Dict[str, Any]], batch_size: int = 500) -> int:
        if label not in NODE_LABELS or not rows:
            return 0
        records = []
        for r in rows:
            nid = r["node_id"]
            name = str(r.get("name") or r.get("title") or r.get("description") or "")
            canon = str(r.get("canonical_name") or name.lower())
            props = {k: v for k, v in r.items() if v is not None}
            records.append((nid, label, name, canon, json.dumps(props)))

        with self._connect() as conn:
            for i in range(0, len(records), batch_size):
                conn.executemany(
                    """
                    INSERT INTO nodes (node_id, label, name, canonical_name, props_json)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(node_id) DO UPDATE SET
                        label=excluded.label,
                        name=excluded.name,
                        canonical_name=excluded.canonical_name,
                        props_json=excluded.props_json
                    """,
                    records[i : i + batch_size],
                )
        return len(records)

    def upsert_relationships_batch(self, rel_type: str, rows: List[Dict[str, Any]], batch_size: int = 500) -> int:
        if rel_type not in RELATIONSHIP_TYPES or not rows:
            return 0
        records = [
            (r["source_id"], rel_type, r["target_id"], json.dumps(r.get("props", {})))
            for r in rows
        ]
        with self._connect() as conn:
            for i in range(0, len(records), batch_size):
                conn.executemany(
                    """
                    INSERT INTO relationships (source_id, rel_type, target_id, props_json)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(source_id, rel_type, target_id) DO UPDATE SET
                        props_json=excluded.props_json
                    """,
                    records[i : i + batch_size],
                )
        return len(records)

    def get_statistics(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            total_rels = conn.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]
            node_counts = {
                row["label"]: row["c"]
                for row in conn.execute("SELECT label, COUNT(*) AS c FROM nodes GROUP BY label").fetchall()
            }
            rel_counts = {
                row["rel_type"]: row["c"]
                for row in conn.execute("SELECT rel_type, COUNT(*) AS c FROM relationships GROUP BY rel_type").fetchall()
            }

        return {
            "backend": "local_sqlite_fallback",
            "total_nodes": total_nodes,
            "total_relationships": total_rels,
            "node_counts_by_type": node_counts,
            "relationship_counts_by_type": rel_counts,
        }

    def search_nodes(self, query: str, label: Optional[str] = None, limit: int = 25) -> List[Dict[str, Any]]:
        q_like = f"%{query.strip().lower()}%"
        sql = "SELECT node_id, label, props_json FROM nodes WHERE (lower(name) LIKE ? OR lower(canonical_name) LIKE ? OR lower(props_json) LIKE ?)"
        params: List[Any] = [q_like, q_like, q_like]
        if label and label in NODE_LABELS:
            sql += " AND label = ?"
            params.append(label)
        sql += " LIMIT ?"
        params.append(limit)

        results: List[Dict[str, Any]] = []
        with self._connect() as conn:
            for row in conn.execute(sql, params).fetchall():
                props = json.loads(row["props_json"])
                props["labels"] = [row["label"]]
                results.append(props)
        return results

    def get_neighbors(self, node_id: str, limit: int = 50) -> Dict[str, Any]:
        with self._connect() as conn:
            center_row = conn.execute(
                "SELECT node_id, label, props_json FROM nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if not center_row:
                return {"center": None, "nodes": [], "edges": []}

            center = json.loads(center_row["props_json"])
            center["labels"] = [center_row["label"]]
            nodes_map: Dict[str, Dict[str, Any]] = {node_id: center}
            edges: List[Dict[str, Any]] = []

            rel_rows = conn.execute(
                """
                SELECT source_id, rel_type, target_id FROM relationships
                WHERE source_id = ? OR target_id = ?
                LIMIT ?
                """,
                (node_id, node_id, limit),
            ).fetchall()

            neighbor_ids = set()
            for r in rel_rows:
                edges.append({"source": r["source_id"], "target": r["target_id"], "type": r["rel_type"]})
                if r["source_id"] != node_id:
                    neighbor_ids.add(r["source_id"])
                if r["target_id"] != node_id:
                    neighbor_ids.add(r["target_id"])

            if neighbor_ids:
                placeholders = ",".join("?" for _ in neighbor_ids)
                for nrow in conn.execute(
                    f"SELECT node_id, label, props_json FROM nodes WHERE node_id IN ({placeholders})",
                    list(neighbor_ids),
                ).fetchall():
                    props = json.loads(nrow["props_json"])
                    props["labels"] = [nrow["label"]]
                    nodes_map[nrow["node_id"]] = props

        return {"center": center, "nodes": list(nodes_map.values()), "edges": edges}

    def retrieve_passages_by_entities(self, entity_ids: List[str], limit: int = 20) -> List[Dict[str, Any]]:
        if not entity_ids:
            return []
        placeholders = ",".join("?" for _ in entity_ids)
        sql = f"""
            SELECT r.source_id AS passage_id,
                   GROUP_CONCAT(DISTINCT n.canonical_name) AS matched_entities,
                   COUNT(DISTINCT r.target_id) AS match_count,
                   p.props_json AS passage_props
            FROM relationships r
            JOIN nodes n ON n.node_id = r.target_id
            JOIN nodes p ON p.node_id = r.source_id
            WHERE r.rel_type IN ('MENTIONS', 'HAS_DIAGNOSIS')
              AND r.target_id IN ({placeholders})
              AND p.label = 'GuidelinePassage'
            GROUP BY r.source_id
            ORDER BY match_count DESC
            LIMIT ?
        """
        passages: List[Dict[str, Any]] = []
        with self._connect() as conn:
            for row in conn.execute(sql, [*entity_ids, limit]).fetchall():
                p_dict = json.loads(row["passage_props"])
                p_dict["matched_entities"] = (row["matched_entities"] or "").split(",")
                p_dict["graph_match_count"] = row["match_count"]
                passages.append(p_dict)
        return passages
