"""Integration tests against real Postgres + pgvector.

Set TEST_DATABASE_URL to run them; CI uses the pgvector/pgvector image.
Vectors are dim=4 so distances stay easy to reason about.
"""

import asyncpg
import pytest

from pg_hybrid_search import HybridIndex


async def fake_embed(text: str) -> list[float]:
    # every query looks along the first axis, i.e. "about vacations"
    return [1.0, 0.0, 0.0, 0.0]


@pytest.fixture
async def index(database_url):
    pool = await asyncpg.create_pool(database_url)
    idx = HybridIndex(pool, dim=4, table="phs_test_chunks", embed=fake_embed)
    await idx.ensure_schema()
    yield idx
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS phs_test_chunks")
    await pool.close()


E_VACATION = [1.0, 0.0, 0.0, 0.0]
E_SALARY = [0.0, 1.0, 0.0, 0.0]
E_MIXED = [0.7, 0.7, 0.0, 0.0]


async def test_text_search_prefix_matches_russian(index):
    await index.upsert("hr.md", ["Оформление отпуска через портал"], tenant="a")
    hits = await index.search_text("отпуск", tenant="a")
    assert len(hits) == 1
    assert hits[0]["doc_id"] == "hr.md"


async def test_tenant_isolation(index):
    await index.upsert("doc", ["отпуск и больничный"], tenant="a")
    assert await index.search_text("отпуск", tenant="b") == []
    assert await index.count(tenant="a") == 1
    assert await index.count(tenant="b") == 0


async def test_vector_search_orders_by_distance(index):
    await index.upsert(
        "doc", ["про отпуск", "про зарплату"],
        embeddings=[E_VACATION, E_SALARY], tenant="a",
    )
    hits = await index.search_vector(E_VACATION, tenant="a")
    assert hits[0]["content"] == "про отпуск"
    assert hits[0]["distance"] == pytest.approx(0.0, abs=1e-5)
    assert hits[1]["distance"] > 0.5


async def test_hybrid_prefers_chunk_matching_both_sides(index):
    await index.upsert(
        "kb.md",
        [
            "Отпуск: заявление за 14 дней",   # matches text and vector
            "Отпуск за свой счёт",            # text only, far vector
            "Time off request how-to",        # vector only
        ],
        embeddings=[E_VACATION, E_SALARY, E_MIXED],
        tenant="a",
    )
    hits = await index.search("отпуск", tenant="a")
    assert hits[0]["content"] == "Отпуск: заявление за 14 дней"
    assert {h["content"] for h in hits} == {
        "Отпуск: заявление за 14 дней",
        "Отпуск за свой счёт",
        "Time off request how-to",
    }


async def test_max_distance_cuts_far_vectors(index):
    await index.upsert("doc", ["совсем про другое"],
                       embeddings=[[0.0, 0.0, 0.0, 1.0]], tenant="a")
    hits = await index.search("нерелевантный запрос", tenant="a", max_distance=0.9)
    assert hits == []


async def test_search_without_embed_is_text_only(index, database_url):
    pool = await asyncpg.create_pool(database_url)
    try:
        text_only = HybridIndex(pool, dim=4, table="phs_test_chunks")
        await index.upsert("doc", ["отпуск"], embeddings=[E_SALARY], tenant="a")
        hits = await text_only.search("отпуск", tenant="a")
        assert len(hits) == 1
    finally:
        await pool.close()


async def test_reupsert_replaces_chunks(index):
    await index.upsert("doc", ["раз", "два", "три"], tenant="a")
    await index.upsert("doc", ["новый текст"], tenant="a")
    assert await index.count(tenant="a") == 1


async def test_delete(index):
    await index.upsert("doc", ["текст"], tenant="a")
    await index.delete("doc", tenant="a")
    assert await index.count(tenant="a") == 0


async def test_meta_roundtrip(index):
    await index.upsert("doc", ["контент про отпуск"], tenant="a",
                       meta={"tags": ["hr", "кадры"]})
    hits = await index.search_text("отпуск", tenant="a")
    assert hits[0]["meta"] == {"tags": ["hr", "кадры"]}


async def test_recent_budget_and_order(index):
    await index.upsert("old", ["x" * 100], tenant="a", updated_at=100)
    await index.upsert("mid", ["y" * 100], tenant="a", updated_at=200)
    await index.upsert("new", ["z" * 100], tenant="a", updated_at=300)

    hits = await index.recent(tenant="a", byte_budget=250)
    assert [h["doc_id"] for h in hits] == ["new", "mid"]

    everything = await index.recent(tenant="a", byte_budget=10_000)
    assert len(everything) == 3
