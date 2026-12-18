"""Clean document titles in manifest, processed JSONs, KG, and FAISS metadata, then run evaluation."""

import json
import os
import sqlite3
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.evaluation.evaluator import build_verified_eval_dataset, run_evaluation
from app.ingestion.downloader import clean_icmr_title, infer_specialty


def main() -> None:
    mpath = Path("data/processed/manifest.json")
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    title_map = {}
    spec_map = {}

    for doc_id, rec in mdata["documents"].items():
        new_title = clean_icmr_title(rec["title"], rec["official_url"])
        pfile = Path("data/processed") / f"{doc_id}.json"
        if pfile.exists():
            pdata = json.loads(pfile.read_text(encoding="utf-8"))
            if new_title.lower() in {"view document", "here", "icmr standard treatment workflow"} and pdata.get("pages"):
                for h in (pdata["pages"][0].get("headings") or []):
                    if len(h) > 6 and not h.lower().startswith("standard treatment"):
                        new_title = h[:100]
                        break
            spec = infer_specialty(new_title, rec["official_url"])
            pdata["title"] = new_title
            pdata["specialty"] = spec
            for pg in pdata.get("pages", []):
                for ps in pg.get("passages", []):
                    ps["doc_title"] = new_title
                    ps["specialty"] = spec
            pfile.write_text(json.dumps(pdata, indent=2), encoding="utf-8")
        else:
            spec = infer_specialty(new_title, rec["official_url"])

        rec["title"] = new_title
        rec["specialty"] = spec
        title_map[doc_id] = new_title
        spec_map[doc_id] = spec

    mpath.write_text(json.dumps(mdata, indent=2), encoding="utf-8")

    # Update FAISS passages_meta.json
    meta_path = Path("data/indexes/passages_meta.json")
    if meta_path.exists():
        metas = json.loads(meta_path.read_text(encoding="utf-8"))
        for m in metas:
            did = m.get("doc_id")
            if did in title_map:
                m["doc_title"] = title_map[did]
                m["specialty"] = spec_map[did]
        meta_path.write_text(json.dumps(metas, indent=2), encoding="utf-8")

    # Update local_kg.db titles
    db_path = Path("data/indexes/local_kg.db")
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        for doc_id, new_title in title_map.items():
            conn.execute(
                "UPDATE nodes SET name=?, canonical_name=? WHERE node_id=?",
                (new_title, new_title.lower(), doc_id),
            )
            rows = conn.execute(
                "SELECT node_id, props_json FROM nodes WHERE label='GuidelinePassage' AND json_extract(props_json, '$.doc_id')=?",
                (doc_id,),
            ).fetchall()
            for nid, pjson in rows:
                pj = json.loads(pjson)
                pj["doc_title"] = new_title
                pj["specialty"] = spec_map[doc_id]
                pj["name"] = f"{new_title} (p.{pj.get('page_number', 1)})"
                conn.execute("UPDATE nodes SET name=?, props_json=? WHERE node_id=?", (pj["name"], json.dumps(pj), nid))
        conn.commit()
        conn.close()

    print(f"Updated clean clinical titles for {len(title_map)} documents.")

    # Rebuild verified evaluation questions from clean titles & run evaluation
    questions = build_verified_eval_dataset()
    print(f"Generated {len(questions)} verified evaluation questions.")
    summary = run_evaluation(questions=questions)
    print(json.dumps({k: v for k, v in summary.items() if k not in {"results", "retrieval_failures"}}, indent=2))


if __name__ == "__main__":
    main()
