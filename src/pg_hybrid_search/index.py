"""Postgres-backed hybrid index: tsvector full-text plus pgvector cosine
similarity in one table, multi-tenant via a plain tenant column.

The table name ends up interpolated into SQL, so it is validated hard.
"""

import json
import re
from typing import Awaitable, Callable

from .fusion import rrf
from .text import build_tsquery

_FTS = "to_tsvector('simple', coalesce(heading,'') || ' ' || content)"

EmbedFn = Callable[[str], Awaitable[list[float]]]


def vec_literal(embedding: list[float]) -> str:
    # pgvector takes vectors as the string '[0.1,0.2,...]'
    return "[" + ",".join(f"{x:.6f}" for x in embedding) + "]"


def _hit(row) -> dict:
    hit = dict(row)
    if isinstance(hit.get("meta"), str):
        hit["meta"] = json.loads(hit["meta"])
    return hit


class HybridIndex:
    def __init__(self, pool, dim: int, table: str = "chunks", embed: EmbedFn | None = None):
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
            raise ValueError(f"suspicious table name: {table!r}")
        self.pool = pool
        self.dim = int(dim)
        self.table = table
        self.embed = embed

    async def ensure_schema(self) -> None:
        t = self.table
        async with self.pool.acquire() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {t} (
                    id BIGSERIAL PRIMARY KEY,
                    tenant TEXT NOT NULL DEFAULT '',
                    doc_id TEXT NOT NULL,
                    heading TEXT,
                    content TEXT NOT NULL,
                    meta JSONB NOT NULL DEFAULT '{{}}',
                    updated_at BIGINT NOT NULL DEFAULT 0,
                    embedding vector({self.dim})
                )
            """)
            await conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_tenant_doc ON {t}(tenant, doc_id)")
            await conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_fts ON {t} USING GIN ({_FTS})")
            # hnsw builds fine on an empty table, unlike ivfflat which
            # needs existing rows to train its lists on
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {t}_emb ON {t} USING hnsw (embedding vector_cosine_ops)"
            )

    async def upsert(self, doc_id: str, chunks: list, embeddings: list[list[float]] | None = None,
                     tenant: str = "", meta: dict | None = None, updated_at: int = 0) -> None:
        """Replaces every chunk of the document. chunks are strings or
        {heading?, content} dicts; embeddings, when given, must align 1:1."""
        norm = [{"content": c} if isinstance(c, str) else c for c in chunks]
        if embeddings is not None and len(embeddings) != len(norm):
            raise ValueError(f"{len(norm)} chunks but {len(embeddings)} embeddings")
        meta_json = json.dumps(meta or {}, ensure_ascii=False)
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    f"DELETE FROM {self.table} WHERE tenant = $1 AND doc_id = $2",
                    tenant, doc_id,
                )
                for i, chunk in enumerate(norm):
                    emb = vec_literal(embeddings[i]) if embeddings is not None else None
                    await conn.execute(
                        f"""INSERT INTO {self.table}
                            (tenant, doc_id, heading, content, meta, updated_at, embedding)
                            VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7::vector)""",
                        tenant, doc_id, chunk.get("heading"), chunk["content"],
                        meta_json, updated_at, emb,
                    )

    async def delete(self, doc_id: str, tenant: str = "") -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                f"DELETE FROM {self.table} WHERE tenant = $1 AND doc_id = $2",
                tenant, doc_id,
            )

    async def count(self, tenant: str = "") -> int:
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                f"SELECT count(*) FROM {self.table} WHERE tenant = $1", tenant,
            )

    async def search_text(self, query: str, tenant: str = "", top_k: int = 24) -> list[dict]:
        q = build_tsquery(query)
        if not q:
            return []
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT id, doc_id, heading, content, meta,
                           ts_rank_cd({_FTS}, to_tsquery('simple', $2)) AS rank
                    FROM {self.table}
                    WHERE tenant = $1 AND {_FTS} @@ to_tsquery('simple', $2)
                    ORDER BY rank DESC LIMIT $3""",
                tenant, q, top_k,
            )
        return [_hit(r) for r in rows]

    async def search_vector(self, embedding: list[float], tenant: str = "",
                            top_k: int = 24) -> list[dict]:
        vec = vec_literal(embedding)
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT id, doc_id, heading, content, meta,
                           embedding <=> $2::vector AS distance
                    FROM {self.table}
                    WHERE tenant = $1 AND embedding IS NOT NULL
                    ORDER BY embedding <=> $2::vector LIMIT $3""",
                tenant, vec, top_k,
            )
        return [_hit(r) for r in rows]

    async def search(self, query: str, tenant: str = "", top_k: int = 8,
                     candidate_k: int = 24, max_distance: float = 0.9) -> list[dict]:
        """Hybrid: text and vector candidates fused with RRF.

        max_distance is cosine distance (0 identical, ~1 unrelated,
        2 opposite); 0.9 cuts the clearly unrelated tail while keeping
        loose matches. Without an embed callback this is text-only.
        """
        if not query.strip():
            return []
        text_hits = await self.search_text(query, tenant, candidate_k)
        vector_hits: list[dict] = []
        if self.embed is not None:
            q_emb = await self.embed(query)
            vector_hits = [
                h for h in await self.search_vector(q_emb, tenant, candidate_k)
                if h["distance"] <= max_distance
            ]
        rankings = [r for r in (text_hits, vector_hits) if r]
        if not rankings:
            return []
        return rrf(*rankings)[:top_k]

    async def recent(self, tenant: str = "", byte_budget: int = 30_000,
                     limit: int = 100) -> list[dict]:
        """Fallback for empty search results (empty index, one-word
        stopword query): newest chunks first, stop before the budget
        overflows so the caller can inject the lot into a prompt."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT id, doc_id, heading, content, meta
                    FROM {self.table} WHERE tenant = $1
                    ORDER BY updated_at DESC, id DESC LIMIT $2""",
                tenant, limit,
            )
        picked: list[dict] = []
        total = 0
        for r in rows:
            hit = _hit(r)
            size = len(hit["content"].encode("utf-8"))
            if total + size > byte_budget:
                break
            picked.append(hit)
            total += size
        return picked
