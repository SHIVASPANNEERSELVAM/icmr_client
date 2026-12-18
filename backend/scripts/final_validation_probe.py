"""Independent validation probe for corpus consistency, ClinicalStep quality, orphans, and metrics."""

import json
import random
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import faiss


def main() -> None:
    timestamp = datetime.now(timezone.utc).isoformat()

    # 1. Manifest vs Processed JSONs vs KG vs FAISS
    mdata = json.loads(Path("data/processed/manifest.json").read_text(encoding="utf-8"))
    manifest_docs = mdata["documents"]
    manifest_by_status = Counter(d["status"] for d in manifest_docs.values())
    manifest_processed_ids = {k for k, v in manifest_docs.items() if v["status"] == "processed"}

    proc_files = sorted(Path("data/processed").glob("icmr_*.json"))
    proc_doc_ids = {p.stem for p in proc_files}
    proc_passage_ids = set()
    for pf in proc_files:
        pdata = json.loads(pf.read_text(encoding="utf-8"))
        for pg in pdata.get("pages", []):
            for ps in pg.get("passages", []):
                if ps.get("passage_text", "").strip():
                    proc_passage_ids.add(ps["passage_id"])

    conn = sqlite3.connect("data/indexes/local_kg.db")
    kg_doc_ids = {r[0] for r in conn.execute("SELECT node_id FROM nodes WHERE label='GuidelineDocument'").fetchall()}
    kg_passage_ids = {r[0] for r in conn.execute("SELECT node_id FROM nodes WHERE label='GuidelinePassage'").fetchall()}
    total_nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    total_rels = conn.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]

    # 2. Orphan nodes
    orphan_rows = conn.execute(
        "SELECT node_id, label, name, props_json FROM nodes n WHERE NOT EXISTS "
        "(SELECT 1 FROM relationships r WHERE r.source_id=n.node_id OR r.target_id=n.node_id)"
    ).fetchall()
    orphans = [{"node_id": r[0], "label": r[1], "name": r[2]} for r in orphan_rows]

    # 3. ClinicalStep inspection
    step_rows = conn.execute(
        "SELECT node_id, json_extract(props_json, '$.doc_id'), json_extract(props_json, '$.page_number'), "
        "json_extract(props_json, '$.description') FROM nodes WHERE label='ClinicalStep'"
    ).fetchall()
    conn.close()

    total_steps = len(step_rows)
    desc_list = [r[3] or "" for r in step_rows]
    exact_unique_steps = len(set(desc_list))
    norm_steps = [re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", "", d.lower())).strip() for d in desc_list]
    near_unique_steps = len(set(norm_steps))
    missing_prov_steps = sum(1 for r in step_rows if not r[1] or r[2] is None)

    random.seed(42)
    sample_100 = random.sample(step_rows, min(100, total_steps))
    classified_sample = []
    seen_sample_norm = set()
    sample_counts = Counter()

    for nid, did, pnum, desc in sample_100:
        d = (desc or "").strip()
        norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", "", d.lower())).strip()
        if norm in seen_sample_norm:
            cat = "duplicate"
        elif len(d) < 25 or (d and d[-1] not in ".!?:)" and len(d.split()) <= 5):
            cat = "incomplete_or_fragment"
        elif d.isupper() or re.match(r"^(table|fig|figure|box|annex|chapter)\b", d, re.I):
            cat = "heading_or_caption"
        elif any(k in d.lower() for k in ("editorial", "advisory", "copyright", "icmr", "hbp of", "published")):
            cat = "non_actionable_boilerplate"
        elif any(k in d.lower() for k in ("assess", "check", "give", "administer", "treat", "refer", "monitor", "test", "perform", "start", "initiate", "avoid", "screen", "history", "exam", "mg", "iv ", "oral", "patient", "blood", "pressure", "follow")):
            cat = "valid_actionable"
        else:
            cat = "uncertain"
        seen_sample_norm.add(norm)
        sample_counts[cat] += 1
        classified_sample.append({
            "node_id": nid,
            "doc_id": did,
            "page": pnum,
            "category": cat,
            "description": d[:140],
        })

    # 4. FAISS inspection
    idx = faiss.read_index("data/indexes/passages.faiss")
    metas = json.loads(Path("data/indexes/passages_meta.json").read_text(encoding="utf-8"))
    faiss_passage_ids = {m["passage_id"] for m in metas}

    # 5. Evaluation recalculation
    ev = json.loads(Path("data/processed/evaluation_results.json").read_text(encoding="utf-8"))
    ans_rows = [r for r in ev["results"] if not r["should_abstain"]]
    abs_rows = [r for r in ev["results"] if r["should_abstain"]]
    recalc = {
        "answerable_count": len(ans_rows),
        "abstention_count": len(abs_rows),
        "recalc_hit_at_5": round(sum(1 for r in ans_rows if r["hit_at_5"]) / max(1, len(ans_rows)), 4),
        "recalc_precision_at_5": round(sum(r["precision_at_5"] for r in ans_rows) / max(1, len(ans_rows)), 4),
        "recalc_mrr": round(sum(r["mrr"] for r in ans_rows) / max(1, len(ans_rows)), 4),
        "recalc_abstention_correctness": round(sum(1 for r in abs_rows if r["abstained"]) / max(1, len(abs_rows)), 4),
        "reported_hit_at_5": ev["hit_at_5"],
        "reported_precision_at_5": ev["precision_at_5"],
        "reported_mrr": ev["mrr"],
        "reported_abstention_correctness": ev["abstention_correctness"],
    }

    snapshot = {
        "snapshot_timestamp": timestamp,
        "corpus": {
            "manifest_total": len(manifest_docs),
            "manifest_by_status": dict(manifest_by_status),
            "processed_json_files": len(proc_files),
            "kg_guideline_documents": len(kg_doc_ids),
            "manifest_processed_minus_kg": sorted(manifest_processed_ids - kg_doc_ids),
            "kg_minus_manifest_processed": sorted(kg_doc_ids - manifest_processed_ids),
            "proc_json_minus_manifest_processed": sorted(proc_doc_ids - manifest_processed_ids),
            "processed_json_passages": len(proc_passage_ids),
            "kg_passages": len(kg_passage_ids),
            "faiss_ntotal": idx.ntotal,
            "faiss_meta_len": len(metas),
            "kg_passages_minus_faiss": len(kg_passage_ids - faiss_passage_ids),
            "faiss_minus_kg_passages": len(faiss_passage_ids - kg_passage_ids),
        },
        "kg_integrity": {
            "total_nodes": total_nodes,
            "total_relationships": total_rels,
            "orphans_count": len(orphans),
            "orphans": orphans,
        },
        "clinical_steps": {
            "total_steps": total_steps,
            "exact_unique_descriptions": exact_unique_steps,
            "exact_duplicates": total_steps - exact_unique_steps,
            "near_unique_normalized": near_unique_steps,
            "near_duplicates": total_steps - near_unique_steps,
            "missing_provenance": missing_prov_steps,
            "sample_100_counts": dict(sample_counts),
            "sample_100_preview": classified_sample[:20],
        },
        "metric_recalculation": recalc,
    }
    Path("../audit/validation_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in snapshot.items() if k != "clinical_steps"}, indent=2))
    print("CLINICAL_STEPS_SUMMARY:", json.dumps({k: v for k, v in snapshot["clinical_steps"].items() if k != "sample_100_preview"}, indent=2))


if __name__ == "__main__":
    main()
