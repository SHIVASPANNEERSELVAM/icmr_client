"""Document manifest management for official ICMR guidelines."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from app.config import settings


class DocumentRecord(BaseModel):
    doc_id: str
    title: str
    specialty: str = "General"
    official_url: str
    source_page_url: str = ""
    local_path: str = ""
    sha256: str = ""
    file_size_bytes: int = 0
    retrieval_date: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: str = "1.0"
    page_count: int = 0
    status: str = "pending"  # pending, downloaded, processed, failed, corrupted, duplicate
    is_scanned: bool = False
    ocr_applied: bool = False
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentManifest:
    """Persistent JSON manifest of official ICMR documents."""

    def __init__(self, manifest_path: Optional[Path] = None) -> None:
        self.manifest_path = manifest_path or (settings.PROCESSED_DIR / "manifest.json")
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: Dict[str, DocumentRecord] = {}
        self.load()

    def load(self) -> None:
        if self.manifest_path.exists():
            try:
                raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                self.records = {
                    k: DocumentRecord(**v) for k, v in raw.get("documents", {}).items()
                }
            except Exception:
                self.records = {}

    def save(self) -> None:
        payload = {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_documents": len(self.records),
            "documents": {k: v.model_dump() for k, v in self.records.items()},
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert(self, record: DocumentRecord) -> None:
        self.records[record.doc_id] = record
        self.save()

    def get(self, doc_id: str) -> Optional[DocumentRecord]:
        return self.records.get(doc_id)

    def find_by_hash(self, sha256: str) -> Optional[DocumentRecord]:
        if not sha256:
            return None
        for rec in self.records.values():
            if rec.sha256 == sha256 and rec.status in {"downloaded", "processed"}:
                return rec
        return None

    def find_by_url(self, url: str) -> Optional[DocumentRecord]:
        for rec in self.records.values():
            if rec.official_url == url:
                return rec
        return None

    def list_all(self) -> List[DocumentRecord]:
        return list(self.records.values())

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
