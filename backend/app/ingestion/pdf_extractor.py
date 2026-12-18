"""Page-by-page PDF text, heading, table, and OCR extraction for ICMR guidelines."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF
import pdfplumber
from pydantic import BaseModel, Field

from app.config import settings
from app.ingestion.manifest import DocumentManifest, DocumentRecord
from app.logging_config import logger


class ExtractedPassage(BaseModel):
    passage_id: str
    doc_id: str
    doc_title: str
    official_url: str
    specialty: str
    page_number: int
    section_title: str
    passage_text: str
    extraction_timestamp: str
    doc_version: str
    doc_sha256: str
    has_table: bool = False


class ExtractedPage(BaseModel):
    page_id: str
    doc_id: str
    page_number: int
    text: str
    headings: List[str] = Field(default_factory=list)
    tables: List[str] = Field(default_factory=list)
    ocr_used: bool = False
    passages: List[ExtractedPassage] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    doc_id: str
    title: str
    specialty: str
    official_url: str
    sha256: str
    version: str
    page_count: int
    is_scanned: bool = False
    ocr_applied: bool = False
    extraction_timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    pages: List[ExtractedPage] = Field(default_factory=list)


def _extract_layout_aware_text(fitz_page: fitz.Page) -> str:
    """Extract multi-column reading-order text while removing repetitive headers/footers."""
    blocks = fitz_page.get_text("blocks", sort=True) or []
    header_footer_re = re.compile(
        r"^(?:page\s+\d+(?:\s+of\s+\d+)?|standard\s+treatment\s+workflow\s*\(?stw\)?|"
        r"department\s+of\s+health\s+research|icmr\s*-\s*stw)$",
        re.I,
    )
    cleaned_blocks: List[str] = []
    for b in blocks:
        # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
        if len(b) < 5 or not isinstance(b[4], str):
            continue
        raw = b[4].strip()
        if not raw:
            continue
        lines = []
        for ln in raw.splitlines():
            s = ln.strip()
            if not s or header_footer_re.match(s):
                continue
            lines.append(s)
        if lines:
            cleaned_blocks.append("\n".join(lines))
    return "\n\n".join(cleaned_blocks)


def _try_ocr_page(fitz_page: fitz.Page) -> str:
    """Attempt OCR fallback using Tesseract if available."""
    if not settings.OCR_ENABLED:
        return ""
    try:
        import pytesseract
        from PIL import Image
        import io

        if settings.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

        pix = fitz_page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img) or ""
    except Exception as exc:
        logger.debug("OCR unavailable or failed on page: %s", exc)
        return ""


def _extract_headings_from_blocks(fitz_page: fitz.Page) -> List[str]:
    """Identify likely section headings using font size and uppercase/clinical pattern heuristics."""
    headings: List[str] = []
    try:
        blocks = fitz_page.get_text("dict").get("blocks", [])
        sizes: List[float] = []
        spans_info: List[tuple[float, str]] = []
        for b in blocks:
            for line in b.get("lines", []):
                line_text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                if not line_text:
                    continue
                max_size = max((s.get("size", 0.0) for s in line.get("spans", [])), default=0.0)
                sizes.append(max_size)
                spans_info.append((max_size, line_text))

        median_size = sorted(sizes)[len(sizes) // 2] if sizes else 10.0
        for sz, txt in spans_info:
            clean = " ".join(txt.split())
            if len(clean) < 3 or len(clean) > 120:
                continue
            if sz >= median_size * 1.15 or (clean.isupper() and len(clean.split()) <= 10):
                if clean not in headings:
                    headings.append(clean)
    except Exception:
        pass
    return headings[:15]


def _chunk_page_text(
    text: str,
    headings: List[str],
    doc: DocumentRecord,
    page_number: int,
    timestamp: str,
    has_table: bool,
    max_chars: int = 900,
    overlap: int = 120,
) -> List[ExtractedPassage]:
    """Split page text into meaningful, section-aware passages preserving provenance."""
    passages: List[ExtractedPassage] = []
    clean_text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not clean_text:
        return passages

    current_section = headings[0] if headings else f"Page {page_number}"
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean_text) if p.strip()]

    buffer = ""
    chunk_idx = 0

    def flush_buffer(buf: str, sec: str) -> None:
        nonlocal chunk_idx
        buf = buf.strip()
        if len(buf) < 25:
            return
        chunk_idx += 1
        pid_raw = f"{doc.doc_id}:p{page_number}:c{chunk_idx}:{buf[:60]}"
        pid = f"{doc.doc_id}_p{page_number}_{chunk_idx}_{hashlib.sha1(pid_raw.encode()).hexdigest()[:8]}"
        passages.append(
            ExtractedPassage(
                passage_id=pid,
                doc_id=doc.doc_id,
                doc_title=doc.title,
                official_url=doc.official_url,
                specialty=doc.specialty,
                page_number=page_number,
                section_title=sec,
                passage_text=buf,
                extraction_timestamp=timestamp,
                doc_version=doc.version,
                doc_sha256=doc.sha256,
                has_table=has_table,
            )
        )

    for para in paragraphs:
        if para in headings:
            if buffer:
                flush_buffer(buffer, current_section)
                buffer = ""
            current_section = para
            continue

        if len(buffer) + len(para) + 2 <= max_chars:
            buffer = f"{buffer}\n\n{para}".strip() if buffer else para
        else:
            if buffer:
                flush_buffer(buffer, current_section)
                tail = buffer[-overlap:] if len(buffer) > overlap else ""
                buffer = f"{tail}\n\n{para}".strip() if tail else para
            else:
                # Paragraph longer than max_chars: split by sentences
                sentences = re.split(r"(?<=[.!?])\s+", para)
                sub = ""
                for sent in sentences:
                    if len(sub) + len(sent) + 1 <= max_chars:
                        sub = f"{sub} {sent}".strip() if sub else sent
                    else:
                        if sub:
                            flush_buffer(sub, current_section)
                        sub = sent
                if sub:
                    buffer = sub

    if buffer:
        flush_buffer(buffer, current_section)

    return passages


class PDFExtractor:
    """Extracts page-level text, tables, headings, and passages from PDFs."""

    def __init__(self, manifest: Optional[DocumentManifest] = None) -> None:
        self.manifest = manifest or DocumentManifest()
        self.processed_dir = settings.PROCESSED_DIR
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def extract_document(self, record: DocumentRecord) -> Optional[ExtractedDocument]:
        pdf_path = Path(record.local_path)
        if not pdf_path.exists():
            record.status = "failed"
            record.error_message = f"PDF file missing at {pdf_path}"
            self.manifest.upsert(record)
            return None

        timestamp = datetime.now(timezone.utc).isoformat()
        pages: List[ExtractedPage] = []
        scanned_pages = 0
        ocr_applied_any = False

        try:
            fitz_doc = fitz.open(str(pdf_path))
        except Exception as exc:
            record.status = "corrupted"
            record.error_message = f"PyMuPDF failed to open PDF: {exc}"
            self.manifest.upsert(record)
            return None

        plumber_doc = None
        try:
            if len(fitz_doc) <= 30:
                plumber_doc = pdfplumber.open(str(pdf_path))
        except Exception as exc:
            logger.warning("pdfplumber could not open %s: %s", pdf_path.name, exc)

        try:
            total_pages = len(fitz_doc)
            if total_pages == 0:
                record.status = "corrupted"
                record.error_message = "PDF has 0 pages"
                self.manifest.upsert(record)
                return None

            for idx in range(total_pages):
                page_num = idx + 1
                fitz_page = fitz_doc[idx]
                raw_text = _extract_layout_aware_text(fitz_page) or (fitz_page.get_text("text") or "")
                ocr_used = False

                if len(raw_text.strip()) < 30:
                    scanned_pages += 1
                    ocr_text = _try_ocr_page(fitz_page)
                    if len(ocr_text.strip()) > len(raw_text.strip()):
                        raw_text = ocr_text
                        ocr_used = True
                        ocr_applied_any = True

                headings = _extract_headings_from_blocks(fitz_page)
                tables_text: List[str] = []

                if plumber_doc and idx < len(plumber_doc.pages):
                    try:
                        raw_tables = plumber_doc.pages[idx].extract_tables() or []
                        for tbl in raw_tables:
                            rows = [
                                " | ".join((cell or "").replace("\n", " ").strip() for cell in row)
                                for row in tbl
                                if row and any(cell and str(cell).strip() for cell in row)
                            ]
                            if rows:
                                tables_text.append("\n".join(rows))
                    except Exception:
                        pass

                combined_text = raw_text.strip()
                if tables_text:
                    combined_text = f"{combined_text}\n\n[Extracted Clinical Table]\n" + "\n\n".join(tables_text)

                passages = _chunk_page_text(
                    text=combined_text,
                    headings=headings,
                    doc=record,
                    page_number=page_num,
                    timestamp=timestamp,
                    has_table=bool(tables_text),
                )

                pages.append(
                    ExtractedPage(
                        page_id=f"{record.doc_id}_page_{page_num}",
                        doc_id=record.doc_id,
                        page_number=page_num,
                        text=combined_text,
                        headings=headings,
                        tables=tables_text,
                        ocr_used=ocr_used,
                        passages=passages,
                    )
                )

            non_empty_pages = sum(1 for p in pages if len(p.text.strip()) > 20)
            if non_empty_pages == 0:
                record.status = "corrupted"
                record.error_message = "No extractable text found in any page (scanned without OCR or empty)"
                record.is_scanned = True
                record.page_count = total_pages
                self.manifest.upsert(record)
                return None

            record.page_count = total_pages
            record.is_scanned = scanned_pages > (total_pages / 2)
            record.ocr_applied = ocr_applied_any
            record.status = "processed"
            record.error_message = None
            self.manifest.upsert(record)

            extracted = ExtractedDocument(
                doc_id=record.doc_id,
                title=record.title,
                specialty=record.specialty,
                official_url=record.official_url,
                sha256=record.sha256,
                version=record.version,
                page_count=total_pages,
                is_scanned=record.is_scanned,
                ocr_applied=record.ocr_applied,
                extraction_timestamp=timestamp,
                pages=pages,
            )

            out_file = self.processed_dir / f"{record.doc_id}.json"
            out_file.write_text(extracted.model_dump_json(indent=2), encoding="utf-8")
            return extracted

        finally:
            fitz_doc.close()
            if plumber_doc:
                plumber_doc.close()

    def extract_all_pending(self, reprocess: bool = False) -> Dict[str, Any]:
        """Extract all downloaded or pending documents."""
        processed_docs = 0
        failed_docs = 0
        total_passages = 0
        errors: List[Dict[str, str]] = []

        for rec in self.manifest.list_all():
            if rec.status in {"duplicate", "corrupted"}:
                continue
            if rec.status == "processed" and not reprocess:
                out_file = self.processed_dir / f"{rec.doc_id}.json"
                if out_file.exists():
                    continue
            if not rec.local_path:
                continue

            extracted = self.extract_document(rec)
            if extracted is None:
                failed_docs += 1
                errors.append({"doc_id": rec.doc_id, "title": rec.title, "error": rec.error_message or "Extraction failed"})
            else:
                processed_docs += 1
                total_passages += sum(len(p.passages) for p in extracted.pages)

        return {
            "processed_documents": processed_docs,
            "failed_documents": failed_docs,
            "extracted_passages": total_passages,
            "errors": errors,
        }
