"""Neo4j Community Edition graph store using official Neo4j Python driver."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from neo4j import GraphDatabase

from app.config import settings
from app.graph.schema import (
    NODE_LABELS,
    RELATIONSHIP_TYPES,
    get_constraint_queries,
    get_index_queries,
)
from app.logging_config import logger


class Neo4jGraphStore:
    """Persistent Neo4j graph store with batch MERGE operations."""

    def __init__(self) -> None:
        self.uri = settings.NEO4J_URI
        self.user = settings.NEO4J_USER
        self.password = settings.NEO4J_PASSWORD
        self.database = settings.NEO4J_DATABASE
        self._driver = None

    def _get_driver(self):
        if self._driver is None:
            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def is_connected(self) -> bool:
        try:
            driver = self._get_driver()
            driver.verify_connectivity()
            return True
        except Exception as exc:
            logger.debug("Neo4j connectivity check failed: %s", exc)
            return False

    def ensure_schema(self) -> None:
        driver = self._get_driver()
        with driver.session(database=self.database) as session:
            for q in get_constraint_queries() + get_index_queries():
                session.run(q)

    def clear_graph(self) -> None:
        driver = self._get_driver()
        with driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")

    def upsert_nodes_batch(self, label: str, rows: List[Dict[str, Any]], batch_size: int = 500) -> int:
        if label not in NODE_LABELS or not rows:
            return 0
        driver = self._get_driver()
        cypher = (
            f"UNWIND $rows AS row "
            f"MERGE (n:{label} {{node_id: row.node_id}}) "
            f"SET n += row.props"
        )
        total = 0
        with driver.session(database=self.database) as session:
            for i in range(0, len(rows), batch_size):
                chunk = [
                    {"node_id": r["node_id"], "props": {k: v for k, v in r.items() if v is not None}}
                    for r in rows[i : i + batch_size]
                ]
                session.run(cypher, rows=chunk)
                total += len(chunk)
        return total

    def upsert_relationships_batch(self, rel_type: str, rows: List[Dict[str, Any]], batch_size: int = 500) -> int:
        if rel_type not in RELATIONSHIP_TYPES or not rows:
            return 0
        driver = self._get_driver()
        cypher = (
            f"UNWIND $rows AS row "
            f"MATCH (a {{node_id: row.source_id}}), (b {{node_id: row.target_id}}) "
            f"MERGE (a)-[r:{rel_type}]->(b) "
            f"SET r += row.props"
        )
        total = 0
        with driver.session(database=self.database) as session:
            for i in range(0, len(rows), batch_size):
                chunk = rows[i : i + batch_size]
                session.run(cypher, rows=chunk)
                total += len(chunk)
        return total

    def get_statistics(self) -> Dict[str, Any]:
        driver = self._get_driver()
        with driver.session(database=self.database) as session:
            total_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            total_rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]

            node_counts: Dict[str, int] = {}
            for lbl in NODE_LABELS:
                c = session.run(f"MATCH (n:{lbl}) RETURN count(n) AS c").single()["c"]
                if c > 0:
                    node_counts[lbl] = c

            rel_counts: Dict[str, int] = {}
            for rtype in RELATIONSHIP_TYPES:
                c = session.run(f"MATCH ()-[r:{rtype}]->() RETURN count(r) AS c").single()["c"]
                if c > 0:
                    rel_counts[rtype] = c

        return {
            "backend": "neo4j",
            "total_nodes": total_nodes,
            "total_relationships": total_rels,
            "node_counts_by_type": node_counts,
            "relationship_counts_by_type": rel_counts,
        }

    def search_nodes(self, query: str, label: Optional[str] = None, limit: int = 25) -> List[Dict[str, Any]]:
        driver = self._get_driver()
        q_low = query.strip().lower()
        label_clause = f":{label}" if label and label in NODE_LABELS else ""
        cypher = (
            f"MATCH (n{label_clause}) "
            f"WHERE toLower(coalesce(n.name, n.title, n.canonical_name, n.description, n.passage_text, '')) CONTAINS $q "
            f"RETURN n, labels(n) AS labels LIMIT $limit"
        )
        results: List[Dict[str, Any]] = []
        with driver.session(database=self.database) as session:
            for rec in session.run(cypher, q=q_low, limit=limit):
                node_props = dict(rec["n"])
                node_props["labels"] = rec["labels"]
                results.append(node_props)
        return results

    def get_neighbors(self, node_id: str, limit: int = 50) -> Dict[str, Any]:
        driver = self._get_driver()
        cypher = (
            "MATCH (n {node_id: $node_id}) "
            "OPTIONAL MATCH (n)-[r]-(m) "
            "RETURN n, labels(n) AS n_labels, type(r) AS r_type, startNode(r).node_id AS src_id, "
            "m, labels(m) AS m_labels LIMIT $limit"
        )
        center = None
        nodes_map: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []

        with driver.session(database=self.database) as session:
            for rec in session.run(cypher, node_id=node_id, limit=limit):
                if center is None and rec["n"] is not None:
                    center = dict(rec["n"])
                    center["labels"] = rec["n_labels"]
                    nodes_map[center["node_id"]] = center
                if rec["m"] is not None and rec["r_type"] is not None:
                    m_props = dict(rec["m"])
                    m_props["labels"] = rec["m_labels"]
                    nodes_map[m_props["node_id"]] = m_props
                    src = rec["src_id"]
                    tgt = m_props["node_id"] if src == node_id else node_id
                    edges.append({"source": src, "target": tgt, "type": rec["r_type"]})

        return {"center": center, "nodes": list(nodes_map.values()), "edges": edges}

    def retrieve_passages_by_entities(self, entity_ids: List[str], limit: int = 20) -> List[Dict[str, Any]]:
        if not entity_ids:
            return []
        driver = self._get_driver()
        cypher = (
            "MATCH (p:GuidelinePassage)-[r:MENTIONS|HAS_DIAGNOSIS]->(e) "
            "WHERE e.node_id IN $entity_ids "
            "WITH p, collect(DISTINCT e.canonical_name) AS matched_entities, count(DISTINCT e) AS match_count "
            "RETURN p, matched_entities, match_count "
            "ORDER BY match_count DESC LIMIT $limit"
        )
        passages: List[Dict[str, Any]] = []
        with driver.session(database=self.database) as session:
            for rec in session.run(cypher, entity_ids=entity_ids, limit=limit):
                p_dict = dict(rec["p"])
                p_dict["matched_entities"] = rec["matched_entities"]
                p_dict["graph_match_count"] = rec["match_count"]
                passages.append(p_dict)
        return passages
