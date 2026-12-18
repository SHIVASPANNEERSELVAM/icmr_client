"""Local FAISS vector store with Ollama, SentenceTransformer, and TF-IDF backends."""

from __future__ import annotations

import json
import os
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import settings
from app.ingestion.pdf_extractor import ExtractedDocument
from app.logging_config import logger


class EmbeddingProvider:
    """Generates normalized dense embeddings using Ollama, SentenceTransformers, or TF-IDF+SVD."""

    def __init__(self) -> None:
        self.backend = settings.EMBEDDING_BACKEND.lower()
        self._st_model = None
        self._tfidf: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._active_backend = self.backend

    def _check_ollama_embed(self) -> bool:
        try:
            r = httpx.post(
                f"{settings.OLLAMA_BASE_URL}/api/embeddings",
                json={"model": settings.OLLAMA_EMBED_MODEL, "prompt": "test"},
                timeout=3.0,
            )
            return r.status_code == 200 and "embedding" in r.json()
        except Exception:
            return False

    def _load_st(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(settings.SENTENCE_TRANSFORMER_MODEL, local_files_only=True)
            except Exception:
                self._st_model = SentenceTransformer(settings.SENTENCE_TRANSFORMER_MODEL)
        return self._st_model

    def fit_and_encode_corpus(self, texts: List[str]) -> Tuple[np.ndarray, str]:
        if not texts:
            return np.zeros((0, 384), dtype="float32"), "none"

        if self.backend == "ollama" and self._check_ollama_embed():
            vecs = []
            with httpx.Client(timeout=30.0) as client:
                for t in texts:
                    resp = client.post(
                        f"{settings.OLLAMA_BASE_URL}/api/embeddings",
                        json={"model": settings.OLLAMA_EMBED_MODEL, "prompt": t[:2000]},
                    )
                    resp.raise_for_status()
                    vecs.append(resp.json()["embedding"])
            arr = np.array(vecs, dtype="float32")
            faiss.normalize_L2(arr)
            self._active_backend = f"ollama:{settings.OLLAMA_EMBED_MODEL}"
            return arr, self._active_backend

        if self.backend in {"sentence-transformers", "ollama"}:
            try:
                model = self._load_st()
                arr = model.encode(texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True).astype("float32")
                faiss.normalize_L2(arr)
                self._active_backend = f"sentence-transformers:{settings.SENTENCE_TRANSFORMER_MODEL}"
                return arr, self._active_backend
            except Exception as exc:
                logger.warning("SentenceTransformer unavailable (%s), falling back to local TF-IDF+SVD", exc)

        # Offline deterministic TF-IDF + SVD fallback
        self._tfidf = TfidfVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2))
        mat = self._tfidf.fit_transform(texts)
        n_comp = min(256, max(2, mat.shape[1] - 1), max(2, mat.shape[0] - 1))
        self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
        arr = self._svd.fit_transform(mat).astype("float32")
        faiss.normalize_L2(arr)
        self._active_backend = "tfidf-svd-fallback"
        return arr, self._active_backend

    def encode_query(self, query: str) -> np.ndarray:
        if self._active_backend.startswith("ollama:"):
            resp = httpx.post(
                f"{settings.OLLAMA_BASE_URL}/api/embeddings",
                json={"model": settings.OLLAMA_EMBED_MODEL, "prompt": query[:2000]},
                timeout=15.0,
            )
            resp.raise_for_status()
            arr = np.array([resp.json()["embedding"]], dtype="float32")
            faiss.normalize_L2(arr)
            return arr

        if self._active_backend.startswith("sentence-transformers:"):
            model = self._load_st()
            arr = model.encode([query], convert_to_numpy=True).astype("float32")
            faiss.normalize_L2(arr)
            return arr

        if self._tfidf is not None and self._svd is not None:
            mat = self._tfidf.transform([query])
            arr = self._svd.transform(mat).astype("float32")
            faiss.normalize_L2(arr)
            return arr

        raise RuntimeError("EmbeddingProvider has not been initialized with an index.")

    def save_state(self, directory: Path, dimension: int = 0, passage_count: int = 0) -> None:
        meta = {
            "active_backend": self._active_backend,
            "model_name": settings.SENTENCE_TRANSFORMER_MODEL if "sentence-transformers" in self._active_backend else self._active_backend,
            "dimension": dimension,
            "passage_count": passage_count,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp_meta = directory / "embedding_meta.json.tmp"
        tmp_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp_meta, directory / "embedding_meta.json")
        if self._tfidf is not None and self._svd is not None:
            tmp_pkl = directory / "tfidf_svd.pkl.tmp"
            with tmp_pkl.open("wb") as f:
                pickle.dump({"tfidf": self._tfidf, "svd": self._svd}, f)
            os.replace(tmp_pkl, directory / "tfidf_svd.pkl")

    def load_state(self, directory: Path) -> Dict[str, Any]:
        meta: Dict[str, Any] = {}
        meta_path = directory / "embedding_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._active_backend = meta.get("active_backend", self.backend)
        pkl_path = directory / "tfidf_svd.pkl"
        if pkl_path.exists():
            with pkl_path.open("rb") as f:
                data = pickle.load(f)
                self._tfidf = data["tfidf"]
                self._svd = data["svd"]
        return meta


class FAISSVectorStore:
    """Persistent FAISS vector index for ICMR guideline passages."""

    def __init__(self, index_dir: Optional[Path] = None) -> None:
        self.index_dir = index_dir or settings.INDEX_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.index_dir / "passages.faiss"
        self.meta_path = self.index_dir / "passages_meta.json"
        self.embedder = EmbeddingProvider()
        self.index: Optional[faiss.Index] = None
        self.passages: List[Dict[str, Any]] = []
        self.load()

    def load(self) -> bool:
        if self.index_path.exists() and self.meta_path.exists():
            try:
                index = faiss.read_index(str(self.index_path))
                passages = json.loads(self.meta_path.read_text(encoding="utf-8"))
                emb_meta = self.embedder.load_state(self.index_dir)
                expected_dim = emb_meta.get("dimension")
                if expected_dim and index.d != expected_dim:
                    logger.error("FAISS dimension mismatch: index=%d vs meta=%d", index.d, expected_dim)
                    return False
                if index.ntotal != len(passages):
                    logger.error("FAISS count mismatch: index=%d vs meta=%d", index.ntotal, len(passages))
                    return False
                self.index = index
                self.passages = passages
                return True
            except Exception as exc:
                logger.warning("Failed to load FAISS index: %s", exc)
        return False

    def is_ready(self) -> bool:
        return self.index is not None and len(self.passages) > 0

    def build_from_processed(self) -> Dict[str, Any]:
        from app.ingestion.manifest import DocumentManifest

        manifest = DocumentManifest()
        valid_ids = {d.doc_id for d in manifest.list_all() if d.status == "processed"}
        processed_files = sorted(settings.PROCESSED_DIR.glob("icmr_*.json"))
        passages: List[Dict[str, Any]] = []
        texts: List[str] = []

        for pfile in processed_files:
            try:
                doc = ExtractedDocument.model_validate_json(pfile.read_text(encoding="utf-8"))
            except Exception:
                continue
            if valid_ids and doc.doc_id not in valid_ids:
                continue
            for page in doc.pages:
                for p in page.passages:
                    if not p.passage_text.strip():
                        continue
                    p_dict = p.model_dump()
                    passages.append(p_dict)
                    texts.append(f"{p.doc_title} | {p.section_title} | {p.passage_text}")

        if not passages:
            self.index = None
            self.passages = []
            return {"indexed_passages": 0, "embedding_backend": "none", "status": "empty"}

        # Phase 13 Optimization: Reuse cached embeddings from existing FAISS index by passage_id
        cached_vecs: Dict[str, np.ndarray] = {}
        expected_backend = f"sentence-transformers:{settings.SENTENCE_TRANSFORMER_MODEL}"
        if (
            self.index is not None
            and self.passages
            and len(self.passages) == self.index.ntotal
            and self.embedder._active_backend == expected_backend
        ):
            for i, old_p in enumerate(self.passages):
                pid = old_p.get("passage_id")
                if pid:
                    cached_vecs[pid] = self.index.reconstruct(i)

        missing_indices = [i for i, p in enumerate(passages) if p["passage_id"] not in cached_vecs]
        if not missing_indices and cached_vecs:
            vectors = np.vstack([cached_vecs[p["passage_id"]] for p in passages]).astype("float32")
            active_backend = expected_backend
        elif cached_vecs and len(missing_indices) < len(passages):
            missing_texts = [texts[i] for i in missing_indices]
            new_vecs, active_backend = self.embedder.fit_and_encode_corpus(missing_texts)
            if active_backend == expected_backend and new_vecs.shape[1] == self.index.d:
                for idx_pos, orig_i in enumerate(missing_indices):
                    cached_vecs[passages[orig_i]["passage_id"]] = new_vecs[idx_pos]
                vectors = np.vstack([cached_vecs[p["passage_id"]] for p in passages]).astype("float32")
            else:
                vectors, active_backend = self.embedder.fit_and_encode_corpus(texts)
        else:
            vectors, active_backend = self.embedder.fit_and_encode_corpus(texts)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        tmp_idx = self.index_dir / "passages.faiss.tmp"
        tmp_meta = self.index_dir / "passages_meta.json.tmp"
        faiss.write_index(index, str(tmp_idx))
        tmp_meta.write_text(json.dumps(passages, indent=2), encoding="utf-8")
        os.replace(tmp_idx, self.index_path)
        os.replace(tmp_meta, self.meta_path)
        self.embedder.save_state(self.index_dir, dimension=dim, passage_count=len(passages))

        self.index = index
        self.passages = passages

        logger.info("FAISS index built: %d passages (%s, dim=%d)", len(passages), active_backend, dim)
        return {
            "indexed_passages": len(passages),
            "embedding_backend": active_backend,
            "dimension": dim,
            "status": "ready",
        }

    def search(self, query: str, top_k: int = 15) -> List[Dict[str, Any]]:
        if not self.is_ready():
            return []
        q_vec = self.embedder.encode_query(query)
        scores, indices = self.index.search(q_vec, min(top_k, len(self.passages)))
        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.passages):
                continue
            item = dict(self.passages[idx])
            item["vector_score"] = float(max(0.0, score))
            results.append(item)
        return results
