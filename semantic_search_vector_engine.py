"""Semantic search with concept embeddings, from scratch.

Instead of matching exact words, each document is embedded
into a vector over meaning dimensions (sports, technology,
food, ...).  Synonyms such as "cricket" and "wicket" light up
the same dimension, so a query can find documents that never
contain the query word itself.
"""

import math
from collections import Counter

# Each concept dimension lists words that express that meaning.
CONCEPTS = {
    "sport": ["cricket", "wicket", "batsman", "football", "goal",
              "match", "tournament", "athlete"],
    "technology": ["python", "code", "software", "computer", "data",
                   "algorithm", "app", "programming"],
    "food": ["recipe", "curry", "spices", "cooking", "baking",
             "flavour", "kitchen", "dinner"],
    "space": ["rocket", "satellite", "orbit", "astronaut", "planet",
              "telescope", "mission", "stars"],
    "money": ["budget", "savings", "investment", "price", "bank",
              "loan", "income", "expense"],
    "health": ["exercise", "sleep", "diet", "yoga", "fitness",
               "doctor", "vitamin", "running"],
}

WORD_TO_CONCEPT = {word: concept
                   for concept, words in CONCEPTS.items() for word in words}
DIMENSIONS = sorted(CONCEPTS)


def tokenise(text):
    return [w.strip(".,!?;:").lower() for w in text.split()]


def embed(text):
    """Embed text as a normalised concept vector."""
    counts = Counter()
    for word in tokenise(text):
        concept = WORD_TO_CONCEPT.get(word)
        if concept:
            counts[concept] += 1
    vector = [counts.get(dim, 0) for dim in DIMENSIONS]
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def cosine(a, b):
    """Cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


class SemanticIndex:
    """A tiny in-memory semantic search index."""

    def __init__(self):
        self.documents = []
        self.vectors = []

    def add(self, title, text):
        self.documents.append((title, text))
        self.vectors.append(embed(title + " " + text))

    def search(self, query, limit=3):
        """Rank documents by cosine similarity to the query embedding."""
        query_vector = embed(query)
        scored = [(cosine(query_vector, vector), title)
                  for vector, (title, _) in zip(self.vectors, self.documents)]
        scored.sort(reverse=True)
        return [(title, score) for score, title in scored[:limit]
                if score > 0]

    def keyword_search(self, query, limit=3):
        """Plain exact-word search, for comparison."""
        words = set(tokenise(query))
        scored = []
        for title, text in self.documents:
            overlap = len(words & set(tokenise(title + " " + text)))
            if overlap:
                scored.append((overlap, title))
        scored.sort(reverse=True)
        return [(title, score) for score, title in scored[:limit]]


def build_index():
    index = SemanticIndex()
    index.add("Match report", "The batsman defended his wicket through "
              "the tournament final")
    index.add("Python tips", "Clean code and a smart algorithm make "
              "software faster")
    index.add("Dinner ideas", "A curry recipe with spices for the "
              "kitchen tonight")
    index.add("Launch day", "The rocket carried a satellite into "
              "orbit on its mission")
    index.add("Money basics", "A monthly budget grows savings and "
              "controls expense")
    index.add("Stay fit", "Daily exercise, yoga and good sleep "
              "improve fitness")
    index.add("Data careers", "Programming with data is a growing "
              "computer skill")
    return index


def main():
    index = build_index()
    print("Semantic Search Vector Engine")
    print("=" * 40)
    print("Dimensions:", ", ".join(DIMENSIONS))
    for query in ("cricket game", "coding on a computer",
                  "healthy lifestyle", "saving cash"):
        print(f"\nQuery: {query!r}")
        print("  semantic:", [(t, round(s, 2)) for t, s in index.search(query)])
        print("  keyword :", index.keyword_search(query) or "no exact matches")


if __name__ == "__main__":
    main()
