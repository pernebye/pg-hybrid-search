from pg_hybrid_search import rrf


def _ranked(*ids):
    return [{"id": i} for i in ids]


def test_item_in_both_lists_wins():
    fused = rrf(_ranked(1, 2, 3), _ranked(4, 1, 5))
    assert fused[0]["id"] == 1


def test_scores_accumulate():
    fused = rrf(_ranked(1), _ranked(1))
    assert fused[0]["score"] == 2 / 61


def test_single_list_keeps_order():
    fused = rrf(_ranked(7, 8, 9))
    assert [f["id"] for f in fused] == [7, 8, 9]


def test_k_flattens_rank_gap():
    # with k=0 topping one list outweighs appearing deep in two lists;
    # with the default k=60 the double appearance wins
    top_of_one = _ranked(1, 2)
    deep_in_two = (_ranked(9, 8, 7, 6, 2), _ranked(5, 4, 3, 9, 2))
    loose = rrf(top_of_one, *deep_in_two, k=60)
    assert loose[0]["id"] == 2


def test_item_fields_survive():
    fused = rrf([{"id": 1, "content": "text", "meta": {"a": 1}}])
    assert fused[0]["content"] == "text"
    assert fused[0]["meta"] == {"a": 1}
