import pytest

from pg_hybrid_search import HybridIndex, vec_literal


def test_vec_literal_format():
    assert vec_literal([1.0, 0.5]) == "[1.000000,0.500000]"


def test_table_name_validated():
    with pytest.raises(ValueError):
        HybridIndex(None, dim=4, table="chunks; drop table users")
    with pytest.raises(ValueError):
        HybridIndex(None, dim=4, table="Chunks")


async def test_upsert_length_mismatch_raises():
    idx = HybridIndex(None, dim=4)
    with pytest.raises(ValueError):
        await idx.upsert("doc", ["a", "b"], embeddings=[[0.0] * 4])
