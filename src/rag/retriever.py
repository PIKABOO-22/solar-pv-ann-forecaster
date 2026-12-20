"""
Local Persistent ChromaDB Vector Retriever for SolarBrain Engineering RAG.

Ingests and chunks markdown documents from `data/knowledge_base/*.md` by section,
indexes them into a persistent local ChromaDB store (`data/chroma_db/`), and
exposes `retrieve_engineering_docs(query, top_k=3)` returning ranked,
source-traceable excerpts.

IMPORTANT: Never prints to stdout so it is safe to import inside stdio MCP servers.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

# Disable ChromaDB telemetry before import so no unexpected network calls or stdout noise occur
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import numpy as np
from chromadb.config import Settings
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

logger = logging.getLogger("solarbrain.rag")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[RAG] %(levelname)s: %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.WARNING)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_KB_DIR = ROOT_DIR / "data" / "knowledge_base"
DEFAULT_CHROMA_DIR = ROOT_DIR / "data" / "chroma_db"
COLLECTION_NAME = "solar_engineering_kb"


class _LocalHashEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    Deterministic zero-dependency offline fallback embedding function (384-dim L2-normalized
    word + bigram feature hashing) used ONLY if ONNX MiniLM weights are unavailable offline.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "solarbrain_local_hash_fallback"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "_LocalHashEmbeddingFunction":
        return _LocalHashEmbeddingFunction(dim=int(config.get("dim", 384)))

    def _embed_one(self, text: str) -> list[float]:
        import math

        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [self._embed_one(doc) for doc in input]

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self.__call__(input)


class _LocalONNXMiniLMEmbeddingFunction(chromadb.EmbeddingFunction):
    """
    Local 384-dim all-MiniLM-L6-v2 embedding function running directly on CPU via
    onnxruntime + HuggingFace tokenizers (compatible with both tokenizers 0.x and 1.x).
    Zero paid API keys; runs 100% locally offline once model files are cached.
    """

    def __init__(self, model_dir: Path, max_length: int = 256) -> None:
        import onnxruntime as ort
        import tokenizers

        self._model_dir = Path(model_dir)
        onnx_dir = self._model_dir / "onnx"
        model_path = onnx_dir / "model.onnx"
        tok_path = onnx_dir / "tokenizer.json"
        if not model_path.exists() or not tok_path.exists():
            # Trigger Chroma's one-time model download/extract into model_dir
            ONNXMiniLM_L6_V2.DOWNLOAD_PATH = self._model_dir
            helper = ONNXMiniLM_L6_V2()
            helper._download_model_if_not_exists()

        tok = tokenizers.Tokenizer.from_file(str(tok_path))
        if hasattr(tok, "compile"):
            self._tokenizer = tok.compile()
        else:
            self._tokenizer = tok
        self._max_length = int(max_length)
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def name() -> str:
        return "onnx_minilm_l6_v2_local"

    def get_config(self) -> dict[str, Any]:
        return {"model_dir": str(self._model_dir), "max_length": self._max_length}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "_LocalONNXMiniLMEmbeddingFunction":
        return _LocalONNXMiniLMEmbeddingFunction(
            model_dir=Path(config["model_dir"]),
            max_length=int(config.get("max_length", 256)),
        )

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = self._tokenizer.encode_batch(list(texts))
        max_len = min(self._max_length, max(len(e.ids) for e in encoded))
        max_len = max(1, max_len)

        batch_size = len(encoded)
        input_ids = np.zeros((batch_size, max_len), dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_len), dtype=np.int64)
        token_type_ids = np.zeros((batch_size, max_len), dtype=np.int64)

        for i, enc in enumerate(encoded):
            n = min(len(enc.ids), max_len)
            input_ids[i, :n] = enc.ids[:n]
            attention_mask[i, :n] = enc.attention_mask[:n]
            if hasattr(enc, "type_ids") and enc.type_ids:
                token_type_ids[i, :n] = enc.type_ids[:n]

        outputs = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )
        token_embeddings = outputs[0]  # (batch, seq_len, 384)
        mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        summed = np.sum(token_embeddings * mask_expanded, axis=1)
        counts = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), a_min=1e-12, a_max=None)
        normalized = pooled / norms
        return normalized.astype(np.float32).tolist()

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._encode(input)

    def embed_query(self, input: list[str]) -> list[list[float]]:
        return self._encode(input)


def _get_embedding_function(chroma_dir: Path) -> Any:
    """
    Create local ONNX all-MiniLM-L6-v2 semantic embedding function (runs locally via
    onnxruntime with zero paid API keys). Caches ONNX files under `chroma_dir / "onnx_cache"`
    so both sandboxed and offline runs remain self-contained.
    """
    onnx_cache_dir = chroma_dir / "onnx_cache" / "all-MiniLM-L6-v2"
    onnx_cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        ef = _LocalONNXMiniLMEmbeddingFunction(model_dir=onnx_cache_dir)
        _ = ef(["solar photovoltaic"])
        return ef
    except Exception as exc:
        logger.warning(
            "Local ONNX MiniLM-L6-v2 unavailable (%s); falling back to local hash embeddings.",
            exc,
        )
        return _LocalHashEmbeddingFunction(dim=384)


def parse_markdown_sections(md_path: Path) -> list[dict[str, str]]:
    """
    Split a markdown engineering document into structured section chunks by `## ` headers.
    Preserves document title and header metadata context on each chunk.
    """
    raw = md_path.read_text(encoding="utf-8").strip()
    lines = raw.splitlines()

    doc_title = md_path.stem
    header_meta_lines: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    current_section: str | None = None
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            doc_title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            if current_section is not None:
                sections.append((current_section, current_lines))
            current_section = stripped[3:].strip()
            current_lines = []
            continue
        if current_section is None:
            if stripped and stripped != "---":
                header_meta_lines.append(stripped)
        else:
            current_lines.append(line)

    if current_section is not None:
        sections.append((current_section, current_lines))

    # Fallback if a markdown file had no `## ` headers
    if not sections:
        sections = [("Overview", lines)]

    meta_prefix = " | ".join(header_meta_lines[:4])
    chunks: list[dict[str, str]] = []
    for idx, (sec_title, sec_body_lines) in enumerate(sections, start=1):
        body_text = "\n".join(sec_body_lines).strip()
        if not body_text:
            continue
        embed_text = (
            f"Document: {doc_title}\n"
            f"Source: {md_path.name}\n"
            f"Section: {sec_title}\n"
            + (f"Metadata: {meta_prefix}\n" if meta_prefix else "")
            + f"\n{body_text}"
        )
        chunks.append(
            {
                "id": f"{md_path.name}::sec_{idx:02d}",
                "source_file": md_path.name,
                "doc_title": doc_title,
                "section": sec_title,
                "text": embed_text,
                "excerpt": body_text,
            }
        )
    return chunks


def _compute_kb_fingerprint(kb_dir: Path) -> str:
    """Compute a stable SHA-256 fingerprint across all markdown files in kb_dir."""
    hasher = hashlib.sha256()
    for md_file in sorted(kb_dir.glob("*.md")):
        hasher.update(md_file.name.encode("utf-8"))
        hasher.update(md_file.read_bytes())
    return hasher.hexdigest()


class SolarKnowledgeRetriever:
    """Persistent local ChromaDB retriever for SolarBrain engineering documents."""

    def __init__(
        self,
        kb_dir: Path | None = None,
        chroma_dir: Path | None = None,
    ) -> None:
        self.kb_dir = Path(kb_dir) if kb_dir else DEFAULT_KB_DIR
        self.chroma_dir = Path(chroma_dir) if chroma_dir else DEFAULT_CHROMA_DIR
        self.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.embedding_fn = _get_embedding_function(self.chroma_dir)
        self.embedding_backend = type(self.embedding_fn).__name__
        self.client = chromadb.PersistentClient(
            path=str(self.chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self._sync_collection()

    def _sync_collection(self) -> Any:
        """Build or incrementally synchronize the ChromaDB collection with markdown docs."""
        if not self.kb_dir.exists():
            raise FileNotFoundError(f"Knowledge base directory not found: {self.kb_dir}")

        md_files = sorted(self.kb_dir.glob("*.md"))
        if not md_files:
            raise FileNotFoundError(f"No markdown documents found in: {self.kb_dir}")

        fingerprint = _compute_kb_fingerprint(self.kb_dir)
        fp_file = self.chroma_dir / ".kb_fingerprint"
        expected_fp = f"{fingerprint}::{self.embedding_backend}"

        collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        needs_rebuild = True
        if fp_file.exists() and collection.count() > 0:
            if fp_file.read_text(encoding="utf-8").strip() == expected_fp:
                needs_rebuild = False

        if needs_rebuild:
            all_chunks: list[dict[str, str]] = []
            for md_file in md_files:
                all_chunks.extend(parse_markdown_sections(md_file))

            # Clear stale collection cleanly before re-indexing (handles changed embedding dims too)
            try:
                self.client.delete_collection(name=COLLECTION_NAME)
            except Exception:
                pass
            collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            collection.upsert(
                ids=[c["id"] for c in all_chunks],
                documents=[c["text"] for c in all_chunks],
                metadatas=[
                    {
                        "source_file": c["source_file"],
                        "doc_title": c["doc_title"],
                        "section": c["section"],
                        "excerpt": c["excerpt"],
                    }
                    for c in all_chunks
                ],
            )
            fp_file.write_text(expected_fp, encoding="utf-8")

        return collection

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Query the persistent ChromaDB store and return ranked source-traceable excerpts."""
        clean_query = str(query).strip()
        if not clean_query:
            return []

        n_docs = self.collection.count()
        if n_docs == 0:
            return []
        k = max(1, min(int(top_k), n_docs))

        raw_res = self.collection.query(
            query_texts=[clean_query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        ids = raw_res.get("ids", [[]])[0]
        metadatas = raw_res.get("metadatas", [[]])[0]
        distances = raw_res.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for chunk_id, meta, dist in zip(ids, metadatas, distances):
            # ChromaDB cosine distance is in [0, 2]; similarity = 1 - distance
            sim_score = max(0.0, min(1.0, 1.0 - float(dist)))
            excerpt_full = str(meta.get("excerpt", "")).strip()
            # Keep excerpt concise yet rich enough for grounded LLM synthesis
            excerpt = (
                excerpt_full[:900].rstrip() + "..."
                if len(excerpt_full) > 900
                else excerpt_full
            )
            results.append(
                {
                    "chunk_id": str(chunk_id),
                    "source_file": str(meta.get("source_file", "unknown.md")),
                    "doc_title": str(meta.get("doc_title", "")),
                    "section": str(meta.get("section", "General")),
                    "score": round(sim_score, 4),
                    "excerpt": excerpt,
                }
            )
        return results


_RETRIEVER_CACHE: dict[tuple[str, str], SolarKnowledgeRetriever] = {}


def get_retriever(
    kb_dir: Path | None = None,
    chroma_dir: Path | None = None,
) -> SolarKnowledgeRetriever:
    """Return a cached SolarKnowledgeRetriever instance for the given paths."""
    k_dir = str((Path(kb_dir) if kb_dir else DEFAULT_KB_DIR).resolve())
    c_dir = str((Path(chroma_dir) if chroma_dir else DEFAULT_CHROMA_DIR).resolve())
    key = (k_dir, c_dir)
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = SolarKnowledgeRetriever(
            kb_dir=Path(k_dir),
            chroma_dir=Path(c_dir),
        )
    return _RETRIEVER_CACHE[key]


def retrieve_engineering_docs(
    query: str,
    top_k: int = 3,
    kb_dir: Path | None = None,
    chroma_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Public RAG entry point: retrieve top-k engineering knowledge chunks from local ChromaDB.

    Returns a list of dicts containing:
      - source_file: str
      - section: str
      - score: float (cosine similarity in [0.0, 1.0])
      - excerpt: str
      - doc_title: str
      - chunk_id: str
    """
    retriever = get_retriever(kb_dir=kb_dir, chroma_dir=chroma_dir)
    return retriever.retrieve(query=query, top_k=top_k)
