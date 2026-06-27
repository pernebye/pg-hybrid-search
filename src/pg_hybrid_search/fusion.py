def rrf(*rankings: list[dict], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion: score(item) = sum over lists of 1/(k + rank).

    k=60 is the constant from the original paper; it flattens the gap
    between rank 1 and rank 5 so a single list cannot dominate the fusion.
    Items are matched across lists by their "id" key.
    """
    scores: dict = {}
    items: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            key = item["id"]
            items[key] = item
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [{**items[i], "score": scores[i]} for i in ordered]
