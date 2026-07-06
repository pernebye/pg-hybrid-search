# pg-hybrid-search

![ci](https://github.com/pernebye/pg-hybrid-search/actions/workflows/ci.yml/badge.svg)

Hybrid retrieval on plain Postgres: tsvector full-text plus pgvector
cosine similarity, fused with Reciprocal Rank Fusion. No Elasticsearch,
no dedicated vector store — one table in the database you already run.

Built for RAG over content that mixes russian, english and kazakh in the
same document. The full-text side deliberately uses the `simple` config
with prefix matching (`:*`) instead of a language stemmer: `russian` or
`english` configs mangle whatever they were not built for, while
prefix matching recovers most of what stemming would give without
guessing the language. A small russian+english stopword list keeps
queries like "как оформить отпуск" from matching everything.

## Install

```sh
pip install pg-hybrid-search
```

Needs Postgres with the pgvector extension >= 0.5 (the index is hnsw,
which unlike ivfflat builds fine on an empty table).

## Use

Bring your own embeddings — the index stores and compares them, it never
calls an embedding provider itself:

```python
import asyncpg, time
from model2vec import StaticModel
from pg_hybrid_search import HybridIndex

model = StaticModel.from_pretrained("minishlab/potion-multilingual-128M")

async def embed_query(text: str) -> list[float]:
    return model.encode([text])[0].tolist()

pool = await asyncpg.create_pool(dsn)
index = HybridIndex(pool, dim=256, embed=embed_query)
await index.ensure_schema()

chunks = ["Отпуск оформляется заявлением за 14 дней...", "..."]
await index.upsert(
    "hr/vacations.md", chunks,
    embeddings=[v.tolist() for v in model.encode(chunks)],
    tenant="acme", updated_at=int(time.time()),
)

hits = await index.search("как оформить отпуск", tenant="acme", top_k=8)
# [{id, doc_id, heading, content, meta, score}, ...]
```

Without an `embed` callback the same `search()` degrades to full-text
only — handy while you haven't picked an embedding model yet, or when
the model is down.

`upsert` replaces all chunks of a document atomically, so re-indexing a
changed file is just calling it again. `tenant` is a plain text column;
every query is scoped by it, one table serves all customers.

## How ranking works

`search()` takes `candidate_k` results from each side and fuses them
with RRF: `score = Σ 1/(60 + rank)`. A chunk that shows up in both lists
beats a chunk that tops just one — that is the whole trick, and in
practice it is remarkably hard to beat with anything short of a
cross-encoder reranker.

Vector candidates are cut at `max_distance` (cosine distance: 0
identical, ~1 unrelated, 2 opposite; default 0.9) so garbage-far
neighbours don't leak into the fusion when the index has nothing
genuinely close.

## When search finds nothing

An empty result usually means an empty index or a one-word stopword
query, and an agent still needs *something* to work with. `recent()`
returns the newest chunks within a byte budget:

```python
hits = await index.search(query, tenant="acme")
if not hits:
    hits = await index.recent(tenant="acme", byte_budget=30_000)
```

## Scope

asyncpg + pgvector only, by design. Embeddings, chunking and reranking
live on your side of the fence.

## License

MIT
