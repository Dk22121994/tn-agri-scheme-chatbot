"""Prepares the data for the chatbot, one step at a time.

Run from the project folder:  python -m backend.main

A step is skipped if its output file already exists. Delete the file to run it again.
"""
from backend.config import FACTS_FILE, FAISS_DIR, MD_FILE
from backend.knowledge_graph import build_graph, extract_facts
from backend.scraper import scrape_schemes
from backend.vector_store import build_vector_store


def show_schemes():
    """Print the scheme names, to check the scraping."""
    with open(MD_FILE, encoding="utf-8") as f:
        lines = f.read().splitlines()

    print(f"{sum(line.startswith('### ') for line in lines)} schemes:")
    for line in lines:
        if line.startswith("## "):
            print("\n" + line[3:])
        elif line.startswith("### "):
            print("  -", line[4:])


def main():
    # Step 1: web page -> schemes.md
    if MD_FILE.exists():
        print(f"Step 1: using saved {MD_FILE.name}")
    else:
        print("Step 1: scraping the TNAU page...")
        scrape_schemes()
        print(f"Step 1: saved {MD_FILE.name}")
    show_schemes()

    # Step 2: schemes.md -> faiss_index/
    if FAISS_DIR.exists():
        print(f"\nStep 2: using saved {FAISS_DIR.name}")
    else:
        print("\nStep 2: creating embeddings...")
        count = build_vector_store()
        print(f"Step 2: saved {count} chunks in {FAISS_DIR.name}")

    # Step 3: schemes -> facts.json -> Neo4j
    if FACTS_FILE.exists():
        print(f"\nStep 3: using saved {FACTS_FILE.name}")
    else:
        print("\nStep 3: extracting facts with the LLM...")
        extract_facts()
        print(f"Step 3: saved {FACTS_FILE.name}")
    print("Step 3: loading the graph into Neo4j...")
    for relationship, count in build_graph():
        print(f"  {relationship}: {count}")


if __name__ == "__main__":
    main()
