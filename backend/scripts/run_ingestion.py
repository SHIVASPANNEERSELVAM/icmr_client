"""CLI script to run official ICMR STW discovery, download, extraction, KG build, and FAISS indexing."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.graph.graph_manager import GraphManager
from app.ingestion.downloader import ICMRDownloader
from app.ingestion.manifest import DocumentManifest
from app.ingestion.pdf_extractor import PDFExtractor
from app.retrieval.vector_store import FAISSVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ICMR STW ingestion pipeline.")
    parser.add_argument("--max-pdfs", type=int, default=None, help="Optional cap on PDFs to download")
    parser.add_argument("--reprocess", action="store_true", help="Reprocess all PDFs and rebuild KG")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading and process existing PDFs")
    args = parser.parse_args()

    manifest = DocumentManifest()
    if not args.skip_download:
        print("=== 1. Discovering & Downloading Official ICMR PDFs ===")
        dl_res = ICMRDownloader(manifest=manifest).download_all(max_pdfs=args.max_pdfs)
        print(json.dumps(dl_res, indent=2))

    print("=== 2. Extracting Page-by-Page Text, Tables & Passages ===")
    ext_res = PDFExtractor(manifest=manifest).extract_all_pending(reprocess=args.reprocess)
    print(json.dumps(ext_res, indent=2))

    print("=== 3. Building Knowledge Graph ===")
    gm = GraphManager()
    graph_stats = gm.build_graph_from_processed(rebuild=args.reprocess)
    print(json.dumps(graph_stats, indent=2))

    print("=== 4. Building FAISS Vector Index ===")
    idx_res = FAISSVectorStore().build_from_processed()
    print(json.dumps(idx_res, indent=2))


if __name__ == "__main__":
    main()
