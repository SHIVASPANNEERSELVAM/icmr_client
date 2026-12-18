"""Official ICMR Standard Treatment Workflows (STW) PDF discovery and downloader."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.config import settings
from app.ingestion.manifest import DocumentManifest, DocumentRecord
from app.logging_config import logger


OFFICIAL_SEED_URLS = [
    "https://stw.icmr.org.in/",
    "https://www.icmr.gov.in/standard-treatment-workflows-stws",
    "https://www.icmr.gov.in/",
]

ALLOWED_DOMAINS = {"stw.icmr.org.in", "www.icmr.gov.in", "icmr.gov.in", "icmr.org.in"}

SPECIALTY_KEYWORDS = {
    "cardiology": "Cardiology",
    "cardiac": "Cardiology",
    "heart": "Cardiology",
    "hypertension": "Cardiology",
    "neurology": "Neurology",
    "stroke": "Neurology",
    "epilepsy": "Neurology",
    "oncology": "Oncology",
    "cancer": "Oncology",
    "infectious": "Infectious Diseases",
    "tuberculosis": "Infectious Diseases",
    "malaria": "Infectious Diseases",
    "dengue": "Infectious Diseases",
    "respiratory": "Respiratory Medicine",
    "asthma": "Respiratory Medicine",
    "copd": "Respiratory Medicine",
    "pneumonia": "Respiratory Medicine",
    "paediatric": "Paediatrics",
    "pediatric": "Paediatrics",
    "neonatal": "Paediatrics",
    "emergency": "Emergency Medicine",
    "trauma": "Emergency Medicine",
    "endocrinology": "Endocrinology",
    "diabetes": "Endocrinology",
    "thyroid": "Endocrinology",
    "obstetric": "Obstetrics and Gynaecology",
    "gynaec": "Obstetrics and Gynaecology",
    "gynec": "Obstetrics and Gynaecology",
    "maternal": "Obstetrics and Gynaecology",
    "pregnancy": "Obstetrics and Gynaecology",
    "gastro": "Gastroenterology",
    "liver": "Gastroenterology",
    "hepat": "Gastroenterology",
    "nephrology": "Nephrology",
    "kidney": "Nephrology",
    "renal": "Nephrology",
    "orthopaed": "Orthopaedics",
    "orthoped": "Orthopaedics",
    "psychiatr": "Psychiatry",
    "dermatol": "Dermatology",
    "ophthalm": "Ophthalmology",
    "ent": "ENT",
    "urology": "Urology",
    "rheumat": "Rheumatology",
    "haematol": "Haematology",
    "hematol": "Haematology",
}


@dataclass
class DiscoveredPDF:
    url: str
    title: str
    specialty: str
    source_page_url: str


def infer_specialty(text: str, url: str = "") -> str:
    combined = f"{text} {url}".lower()
    for kw, spec in SPECIALTY_KEYWORDS.items():
        if kw in combined:
            return spec
    return "General Medicine"


def sanitize_filename(name: str, max_len: int = 120) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")
    if not cleaned:
        cleaned = "icmr_document"
    if not cleaned.lower().endswith(".pdf"):
        cleaned += ".pdf"
    return cleaned[:max_len]


def clean_icmr_title(link_text: str, url: str) -> str:
    """Derive a clean clinical title, ignoring meaningless link texts like '(19.16 MB)' or 'View'."""
    txt = " ".join((link_text or "").split()).strip()
    is_junk = (
        not txt
        or len(txt) < 4
        or bool(re.fullmatch(r"\(?\s*\d+(?:\.\d+)?\s*(?:KB|MB|GB|bytes?)\s*\)?", txt, re.I))
        or txt.lower() in {"view", "view document", "here", "here .", "download", "pdf", "click here"}
        or bool(re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+\s+\d{4}(?:\s*\(.*\))?", txt))
    )
    if not is_junk:
        cleaned = re.sub(r"\s*\(\s*\d+(?:\.\d+)?\s*(?:KB|MB)\s*\)\s*(?:View)?$", "", txt, flags=re.I).strip() or txt
    else:
        stem = Path(urlparse(url).path).stem
        stem = re.sub(r"^\d{8,}_(?:\d+_)?", "", stem)
        cleaned = stem.replace("_", " ").replace("-", " ").strip()

    # Split CamelCase and common concatenated ICMR prefixes/words
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"^Updated\s*", "", cleaned, flags=re.I)
    for kw in ("hysterectomy", "postpartum", "haemorrhage", "hemorrhage", "benign", "gynaecological", "conditions", "for", "of", "in", "and"):
        cleaned = re.sub(rf"(?i)(?<=[a-z])({kw})(?=[a-z]|$)", r" \1 ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.title() if cleaned else "ICMR Standard Treatment Workflow"


def make_doc_id(url: str) -> str:
    return "icmr_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


class ICMRDownloader:
    """Discovers and downloads official ICMR STW and guideline PDFs."""

    def __init__(self, manifest: Optional[DocumentManifest] = None) -> None:
        self.manifest = manifest or DocumentManifest()
        self.raw_dir = settings.RAW_PDF_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.headers = {
            "User-Agent": "ICMR-Clinical-KG-Research-Bot/1.0 (Academic Research Prototype)"
        }

    def _is_allowed_domain(self, url: str) -> bool:
        netloc = urlparse(url).netloc.lower()
        return any(netloc == d or netloc.endswith("." + d) for d in ALLOWED_DOMAINS)

    def _fetch_with_retry(self, client: httpx.Client, url: str) -> Optional[httpx.Response]:
        last_err = None
        for attempt in range(1, settings.MAX_DOWNLOAD_RETRIES + 1):
            try:
                resp = client.get(url, follow_redirects=True, timeout=settings.REQUEST_TIMEOUT_SECONDS)
                resp.raise_for_status()
                return resp
            except Exception as exc:
                last_err = exc
                logger.warning("Attempt %d/%d failed for %s: %s", attempt, settings.MAX_DOWNLOAD_RETRIES, url, exc)
                if attempt < settings.MAX_DOWNLOAD_RETRIES:
                    time.sleep(1.5 * attempt)
        logger.error("All retries failed for %s: %s", url, last_err)
        return None

    def discover_pdfs(self, max_pages: int = 40) -> Tuple[List[DiscoveredPDF], List[Dict[str, str]]]:
        """Crawl official ICMR STW pages to discover PDF links."""
        discovered: Dict[str, DiscoveredPDF] = {}
        discovery_errors: List[Dict[str, str]] = []
        visited: Set[str] = set()
        queue: List[Tuple[str, int]] = [(u, 0) for u in OFFICIAL_SEED_URLS]

        with httpx.Client(headers=self.headers, verify=True) as client:
            while queue and len(visited) < max_pages:
                page_url, depth = queue.pop(0)
                if page_url in visited or not self._is_allowed_domain(page_url):
                    continue
                visited.add(page_url)

                resp = self._fetch_with_retry(client, page_url)
                if resp is None:
                    discovery_errors.append({"url": page_url, "error": "Failed to fetch official page"})
                    continue

                content_type = resp.headers.get("content-type", "").lower()
                if "application/pdf" in content_type or page_url.lower().endswith(".pdf"):
                    title = Path(urlparse(page_url).path).stem.replace("_", " ").replace("-", " ").strip()
                    discovered[page_url] = DiscoveredPDF(
                        url=page_url,
                        title=title or "ICMR Guideline",
                        specialty=infer_specialty(title, page_url),
                        source_page_url=page_url,
                    )
                    continue

                soup = BeautifulSoup(resp.text, "lxml")
                for a_tag in soup.find_all("a", href=True):
                    href = a_tag["href"].strip()
                    if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("javascript:"):
                        continue
                    abs_url = urljoin(page_url, href)
                    if not self._is_allowed_domain(abs_url):
                        continue

                    link_text = " ".join(a_tag.get_text(" ", strip=True).split())
                    abs_low = abs_url.lower()
                    if ".pdf" in abs_low:
                        # Skip non-clinical administrative/MoU/archive/notice PDFs
                        non_clinical_url_kws = (
                            "list-ap-pr", "icmr_skill_india", "/mou", "/moa/", "tender",
                            "recruitment", "annual_report", "whatsnew", "telephone_directory",
                            "shortlisting", "adjunctfaculty", "publicnotice", "officememorandum",
                            "compendium", "itfmsteam", "saransh", "fellowship", "corrigendum",
                        )
                        if any(skip in abs_low for skip in non_clinical_url_kws):
                            continue
                        title = clean_icmr_title(link_text, abs_url)
                        if abs_url not in discovered:
                            discovered[abs_url] = DiscoveredPDF(
                                url=abs_url,
                                title=title or "ICMR Standard Treatment Workflow",
                                specialty=infer_specialty(f"{title} {page_url}", abs_url),
                                source_page_url=page_url,
                            )
                    elif depth < 2 and any(
                        kw in abs_url.lower()
                        for kw in ("stw", "workflow", "guideline", "special", "volume", "edition", "icmr")
                    ):
                        if abs_url not in visited:
                            queue.append((abs_url, depth + 1))

        logger.info("Discovered %d official ICMR PDFs (%d page errors)", len(discovered), len(discovery_errors))
        return list(discovered.values()), discovery_errors

    def download_all(self, max_pdfs: Optional[int] = None) -> Dict[str, object]:
        """Discover and download official ICMR PDFs, recording all successes and failures."""
        discovered, discovery_errors = self.discover_pdfs()
        if max_pdfs is not None:
            discovered = discovered[:max_pdfs]

        downloaded_count = 0
        duplicate_count = 0
        failed_count = 0
        skipped_existing = 0

        with httpx.Client(headers=self.headers, verify=True) as client:
            for item in discovered:
                doc_id = make_doc_id(item.url)
                existing = self.manifest.get(doc_id)
                if existing and existing.status in {"downloaded", "processed"} and Path(existing.local_path).exists():
                    skipped_existing += 1
                    continue

                resp = self._fetch_with_retry(client, item.url)
                if resp is None:
                    failed_count += 1
                    self.manifest.upsert(
                        DocumentRecord(
                            doc_id=doc_id,
                            title=item.title,
                            specialty=item.specialty,
                            official_url=item.url,
                            source_page_url=item.source_page_url,
                            status="failed",
                            error_message="HTTP download failed after retries",
                        )
                    )
                    continue

                data = resp.content
                if not data or len(data) < 100 or not data[:5].startswith(b"%PDF"):
                    failed_count += 1
                    self.manifest.upsert(
                        DocumentRecord(
                            doc_id=doc_id,
                            title=item.title,
                            specialty=item.specialty,
                            official_url=item.url,
                            source_page_url=item.source_page_url,
                            file_size_bytes=len(data) if data else 0,
                            status="corrupted",
                            error_message="Downloaded content is empty or not a valid PDF",
                        )
                    )
                    continue

                sha256 = hashlib.sha256(data).hexdigest()
                dup = self.manifest.find_by_hash(sha256)
                if dup and dup.doc_id != doc_id:
                    duplicate_count += 1
                    self.manifest.upsert(
                        DocumentRecord(
                            doc_id=doc_id,
                            title=item.title,
                            specialty=item.specialty,
                            official_url=item.url,
                            source_page_url=item.source_page_url,
                            sha256=sha256,
                            file_size_bytes=len(data),
                            status="duplicate",
                            error_message=f"Duplicate of {dup.doc_id} ({dup.title})",
                        )
                    )
                    continue

                filename = sanitize_filename(f"{doc_id}_{item.title}")
                local_path = self.raw_dir / filename
                local_path.write_bytes(data)
                downloaded_count += 1

                self.manifest.upsert(
                    DocumentRecord(
                        doc_id=doc_id,
                        title=item.title,
                        specialty=item.specialty,
                        official_url=item.url,
                        source_page_url=item.source_page_url,
                        local_path=str(local_path),
                        sha256=sha256,
                        file_size_bytes=len(data),
                        status="downloaded",
                        metadata={"content_type": resp.headers.get("content-type", "")},
                    )
                )

        return {
            "discovered": len(discovered),
            "downloaded": downloaded_count,
            "skipped_existing": skipped_existing,
            "duplicates": duplicate_count,
            "failed": failed_count,
            "discovery_errors": discovery_errors,
        }
