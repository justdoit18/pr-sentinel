"""Local Chroma index with local sentence-transformers embeddings.

Deliberately not behind a hosted embeddings API: embeddings are called far more
often than the chat model (every chunk at index time, every query at review time),
so this is the piece most worth keeping free, offline and rate-limit-proof.

Also deliberately talking to chromadb + sentence-transformers directly rather than
through a LangChain vectorstore wrapper. LangChain earns its keep at the LLM layer
(provider swapping); at the storage layer it is a thin pass-through that adds a
version-churn surface for no behavioural gain. Worth being able to say out loud.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from pr_sentinel.config import Settings, get_settings
from pr_sentinel.retrieval.chunker import chunk_repo
from pr_sentinel.state import ContextChunk

_embedder = None


def get_embedder(cfg: Settings | None = None):
    global _embedder
    cfg = cfg or get_settings()
    if _embedder is None:
        from pr_sentinel.quiet import quiet_imports

        with quiet_imports():
            from sentence_transformers import SentenceTransformer

            _embedder = SentenceTransformer(cfg.embedding_model)
    return _embedder


def _collection_name(repo_path: str) -> str:
    h = hashlib.sha1(str(Path(repo_path).resolve()).encode()).hexdigest()[:10]
    return f"prs_{h}"


class CodeIndex:
    def __init__(self, repo_path: str, cfg: Settings | None = None) -> None:
        self.cfg = cfg or get_settings()
        self.repo_path = str(Path(repo_path).resolve())
        self.name = _collection_name(self.repo_path)
        self._client = None
        self._coll = None

    # ------------------------------------------------------------------ backend
    @property
    def collection(self):
        if self._coll is None:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            # Telemetry off: it is a privacy default worth having, and chromadb's
            # posthog integration emits noisy "capture() takes 1 positional argument"
            # warnings on some version combinations. Not something you want scrolling
            # past during a demo.
            self._client = chromadb.PersistentClient(
                path=self.cfg.chroma_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._coll = self._client.get_or_create_collection(
                name=self.name, metadata={"hnsw:space": "cosine"}
            )
        return self._coll

    def count(self) -> int:
        try:
            return self.collection.count()
        except Exception:  # noqa: BLE001 - a missing/corrupt index is just "empty"
            return 0

    # -------------------------------------------------------------------- build
    def build(self, force: bool = False, batch: int = 128) -> int:
        if self.count() > 0 and not force:
            return self.count()
        if force and self.count() > 0:
            self._client.delete_collection(self.name)
            self._coll = None

        chunks = chunk_repo(self.repo_path)
        if not chunks:
            return 0
        embedder = get_embedder(self.cfg)

        for i in range(0, len(chunks), batch):
            part = chunks[i : i + batch]
            texts = [c.text for c in part]
            vecs = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            self.collection.add(
                ids=[f"{c.file}:{c.start_line}-{c.end_line}:{n}" for n, c in enumerate(part, i)],
                documents=texts,
                embeddings=[v.tolist() for v in vecs],
                metadatas=[
                    {"file": c.file, "start_line": c.start_line, "end_line": c.end_line,
                     "symbol": c.symbol, "kind": c.kind}
                    for c in part
                ],
            )
        return len(chunks)

    # -------------------------------------------------------------------- query
    def query(self, queries: list[str], top_k: int = 8) -> list[ContextChunk]:
        if not queries or self.count() == 0:
            return []
        embedder = get_embedder(self.cfg)
        vecs = embedder.encode(queries, show_progress_bar=False, normalize_embeddings=True)
        res = self.collection.query(
            query_embeddings=[v.tolist() for v in vecs],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        best: dict[str, ContextChunk] = {}
        for docs, metas, dists in zip(res["documents"], res["metadatas"], res["distances"]):
            for doc, meta, dist in zip(docs, metas, dists):
                key = f"{meta['file']}:{meta['start_line']}"
                score = round(1.0 - float(dist), 4)          # cosine distance -> similarity
                if key in best and best[key].score >= score:
                    continue
                best[key] = ContextChunk(
                    file=meta["file"], start_line=int(meta["start_line"]),
                    end_line=int(meta["end_line"]), symbol=meta.get("symbol", ""),
                    kind=meta.get("kind", "code"), text=doc, score=score,
                )
        return sorted(best.values(), key=lambda c: -c.score)
