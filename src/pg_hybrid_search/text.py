"""tsquery builder for mixed-language content.

The 'simple' config is deliberate: stemmer configs ('russian', 'english')
mangle whatever language they were not built for, and real knowledge
bases mix russian, english and kazakh inside one document. 'simple' plus
prefix matching (:*) recovers most of what stemming would give, without
guessing the language.
"""

STOPWORDS = frozenset({
    "это", "этот", "эта", "эти", "этим", "этой", "этих", "этому", "этого",
    "тот", "том", "тем", "тех", "тому", "того",
    "как", "так", "там", "тут", "уже", "ещё", "еще", "был", "была", "были", "быть",
    "что", "чем", "чём", "чтобы", "если", "или", "но", "да", "нет", "ну",
    "при", "над", "под", "для", "без", "про", "она", "оно", "они",
    "вот", "вон", "все", "всё", "всех", "всем", "весь",
    "сам", "сама", "сами", "своё", "свой", "своя", "свои",
    "тебе", "тебя", "себе", "себя", "меня", "мне", "нас", "вас", "вам", "ним", "них",
    "ваш", "ваша", "ваши", "наш", "наша", "наши",
    "его", "ему", "ей", "её", "их",
    "кто", "кого", "кому", "где", "куда", "когда", "почему", "зачем",
    "очень", "более", "менее", "много", "мало",
    "the", "and", "for", "with", "from", "this", "that", "these", "those",
    "are", "was", "were", "been", "being",
    "but", "not", "you", "your", "yours", "our", "ours", "their", "theirs",
    "him", "her", "his", "hers", "its", "them",
    "any", "all", "some", "such", "than", "then", "they",
    "what", "which", "who", "whom", "whose", "why", "how",
    "out", "off", "very", "over", "under", "into", "onto", "about", "between",
    "can", "could", "would", "should", "may", "might", "must", "shall", "will",
    "has", "had", "have", "having", "did", "doing", "done",
})


def build_tsquery(query: str) -> str | None:
    terms = []
    for token in query.split():
        token = token.strip().lower()
        token = "".join(ch for ch in token if ch.isalnum() or ch in "-_")
        if len(token) < 3 or token in STOPWORDS:
            continue
        terms.append(f"{token}:*")
    return " | ".join(terms) or None
