"""Deep diagnostic inspection of SQLite KG, FAISS index, manifest, and evaluation results."""

import json
import sqlite3
from pathlib import Path

import faiss


def main() -> None:
    conn = sqlite3.connect("data/indexes/local_kg.db")
    total_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    total_rels = conn.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]
    labels = conn.execute("SELECT label, COUNT(*) FROM nodes GROUP BY label ORDER BY COUNT(*) DESC").fetchall()
    rels = conn.execute("SELECT rel_type, COUNT(*) FROM relationships GROUP BY rel_type ORDER BY COUNT(*) DESC").fetchall()
    orphans = conn.execute(
        "SELECT COUNT(*) FROM nodes n WHERE NOT EXISTS "
        "(SELECT 1 FROM relationships r WHERE r.source_id=n.node_id OR r.target_id=n.node_id)"
    ).fetchone()[0]
    dangling_src = conn.execute(
        "SELECT COUNT(*) FROM relationships r WHERE NOT EXISTS (SELECT 1 FROM nodes n WHERE n.node_id=r.source_id)"
    ).fetchone()[0]
    dangling_tgt = conn.execute(
        "SELECT COUNT(*) FROM relationships r WHERE NOT EXISTS (SELECT 1 FROM nodes n WHERE n.node_id=r.target_id)"
    ).fetchone()[0]
    dup_passages = conn.execute(
        "SELECT COUNT(*) - COUNT(DISTINCT json_extract(props_json, '$.passage_text')) "
        "FROM nodes WHERE label='GuidelinePassage'"
    ).fetchone()[0]
    short_steps = conn.execute(
        "SELECT COUNT(*) FROM nodes WHERE label='ClinicalStep' AND length(json_extract(props_json, '$.description')) < 25"
    ).fetchone()[0]
    sample_steps = [
        r[0]
        for r in conn.execute("SELECT json_extract(props_json, '$.description') FROM nodes WHERE label='ClinicalStep' LIMIT 10").fetchall()
    ]
    missing_prov_passages = conn.execute(
        "SELECT COUNT(*) FROM nodes WHERE label='GuidelinePassage' AND "
        "(json_extract(props_json, '$.official_url') IS NULL OR json_extract(props_json, '$.page_number') IS NULL)"
    ).fetchone()[0]
    conn.close()

    idx = faiss.read_index("data/indexes/passages.faiss")
    metas = json.loads(Path("data/indexes/passages_meta.json").read_text(encoding="utf-8"))
    emb_meta = json.loads(Path("data/indexes/embedding_meta.json").read_text(encoding="utf-8"))

    m = json.loads(Path("data/processed/manifest.json").read_text(encoding="utf-8"))
    non_clinical = [
        {"doc_id": k, "title": v["title"], "url": v["official_url"]}
        for k, v in m["documents"].items()
        if any(
            kw in f"{v['title']} {v['official_url']}".lower()
            for kw in (
                "notification", "telephone", "public notice", "workshop", "shortlisted",
                "interim report", "contact", "compendium", "directory", "adjunct faculty",
                "financial assistance", "holiday", "tender", "vacancy", "corrigendum", "press release",
                "mou", "annual report", "newsletter", "bulletin", "fellowship", "award",
            )
        )
    ]

    eval_path = Path("data/processed/evaluation_results.json")
    eval_failures = []
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        eval_failures = ev.get("retrieval_failures", [])

    report = {
        "db_total_nodes": total_nodes,
        "db_total_relationships": total_rels,
        "orphans": orphans,
        "dangling_source_rels": dangling_src,
        "dangling_target_rels": dangling_tgt,
        "duplicate_passage_texts": dup_passages,
        "missing_provenance_passages": missing_prov_passages,
        "short_steps_lt25_chars": short_steps,
        "sample_steps": sample_steps[:6],
        "faiss_ntotal": idx.ntotal,
        "faiss_dim": idx.d,
        "metas_len": len(metas),
        "embedding_meta": emb_meta,
        "manifest_total": len(m["documents"]),
        "non_clinical_count": len(non_clinical),
        "non_clinical_samples": non_clinical[:15],
        "eval_failures_count": len(eval_failures),
        "eval_failures_sample": eval_failures[:6],
        "labels": dict(labels),
        "rels": dict(rels),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
