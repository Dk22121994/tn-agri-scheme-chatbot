"""Step 2: data/schemes.md -> chunks -> embeddings -> FAISS index

Try it from the project folder:  python -m backend.vector_store
"""
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from backend.config import EMBEDDING_MODEL, FAISS_DIR, MD_FILE


def load_chunks():
    """2a. Cut schemes.md at its headings: one chunk (Document) per scheme."""
    splitter = MarkdownHeaderTextSplitter([("##", "region"), ("###", "scheme")])
    chunks = splitter.split_text(MD_FILE.read_text(encoding="utf-8"))

    # Text above the first scheme (page title, table header) is not a scheme
    chunks = [chunk for chunk in chunks if "scheme" in chunk.metadata]

    # The splitter moves the headings into metadata. Put them back in the text too,
    # so the embedding also knows the scheme name and region.
    for chunk in chunks:
        heading = f"{chunk.metadata['scheme']} ({chunk.metadata['region']})"
        chunk.page_content = f"{heading}\n{chunk.page_content}"
    return chunks


def build_vector_store():
    """2b. Turn every chunk into an embedding and save them in a FAISS index."""
    chunks = load_chunks()
    store = FAISS.from_documents(chunks, OpenAIEmbeddings(model=EMBEDDING_MODEL))
    store.save_local(str(FAISS_DIR))
    return len(chunks)


def load_vector_store():
    """Open the saved FAISS index (no OpenAI cost)."""
    return FAISS.load_local(
        str(FAISS_DIR),
        OpenAIEmbeddings(model=EMBEDDING_MODEL),
        # The index includes a pickle file, which can run code when opened.
        # It is safe here because we created the file ourselves.
        allow_dangerous_deserialization=True,
    )


def search_vectors(store, question, k=4):
    """2c. Return the k closest chunks as (Document, distance). Smaller distance = closer meaning."""
    return store.similarity_search_with_score(question, k=k)


if __name__ == "__main__":
    store = load_vector_store()
    question = input("Question: ")
    for chunk, distance in search_vectors(store, question):
        print(f"\n[distance {distance:.2f}] {chunk.metadata['scheme']} ({chunk.metadata['region']})")
        print(chunk.page_content[:300])
