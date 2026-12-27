"""Step 2 (second half): keyword search with BM25

FAISS compares meanings. BM25 compares words: a scheme scores high when it has the same
words as the question, and a rare word (conoweeder) counts more than a common one (farmers).
There is no OpenAI cost and nothing to save. The index is built in memory when the app starts.

Try it from the project folder:  python -m backend.keyword_search
"""
import re

from rank_bm25 import BM25Okapi

from backend.vector_store import load_chunks

# Words that are in most questions but say nothing about the topic
STOP_WORDS = set(
    "a about am an and any are as at be by can do does for from get give have how i in is it me my of on "
    "or scheme schemes should that the there this to under what when where which who will with you".split()
)


def to_words(text):
    """2d. "Which schemes give storage bins?" -> ["storage", "bin"]"""
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP_WORDS:
            continue
        # Simple singular form, so "subsidies" matches "subsidy" and "bins" matches "bin"
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


def load_keyword_index():
    """2e. Count the words of every scheme. Returns the index and the chunks it was built from."""
    chunks = load_chunks()
    return BM25Okapi([to_words(chunk.page_content) for chunk in chunks]), chunks


def search_keywords(index, question, k=4):
    """2f. Return the k best chunks as (Document, score). Bigger score = better match."""
    bm25, chunks = index
    scores = bm25.get_scores(to_words(question))
    ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
    return [(chunk, score) for chunk, score in ranked[:k] if score > 0]  # 0 = no word in common


if __name__ == "__main__":
    index = load_keyword_index()
    question = input("Question: ")
    print("Words searched:", to_words(question))
    for chunk, score in search_keywords(index, question):
        print(f"\n[score {score:.2f}] {chunk.metadata['scheme']} ({chunk.metadata['region']})")
        print(chunk.page_content[:300])
