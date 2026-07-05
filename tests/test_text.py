from pg_hybrid_search import build_tsquery


def test_prefix_terms():
    assert build_tsquery("оформление отпуска") == "оформление:* | отпуска:*"


def test_stopwords_and_short_tokens_dropped():
    assert build_tsquery("как оформить отпуск") == "оформить:* | отпуск:*"
    assert build_tsquery("а б вы") is None


def test_all_stopwords_gives_none():
    assert build_tsquery("это как для") is None


def test_punctuation_stripped():
    assert build_tsquery("отпуск, (заявление)!") == "отпуск:* | заявление:*"


def test_mixed_language():
    assert build_tsquery("deploy на staging") == "deploy:* | staging:*"


def test_empty_query():
    assert build_tsquery("") is None
    assert build_tsquery("   ") is None
