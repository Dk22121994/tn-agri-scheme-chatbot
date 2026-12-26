"""Step 4: question -> FAISS + Neo4j -> one answer from the LLM

Try it from the project folder:  python -m backend.hybrid_rag
"""
import json
import re

from backend.knowledge_graph import driver, get_scheme_facts, llm, search_graph
from backend.vector_store import load_chunks, load_vector_store, search_vectors

store = load_vector_store()


def get_id(chunk):
    """The same id the graph uses, e.g. "Seed Village Scheme (Tamil Nadu)"."""
    return f"{chunk.metadata['scheme']} ({chunk.metadata['region']})"


# --------------------------------------------------
# 4a. RETRIEVE: collect information from FAISS, the graph, or both
# --------------------------------------------------
def retrieve(question, use_vector=True, use_graph=True):
    chunks, cypher, matched, facts, table = [], "", [], [], []

    if use_vector:
        chunks = [chunk for chunk, _ in search_vectors(store, question)]

    if use_graph:
        cypher, facts, table = search_graph(question)
        matched = [row["scheme"] for row in facts]

    # Hybrid: each side fills in what the other side found
    if use_vector and use_graph:
        found = [get_id(chunk) for chunk in chunks]
        # graph found the scheme, FAISS did not -> add its page text
        chunks += [c for c in load_chunks() if get_id(c) in matched and get_id(c) not in found]
        # FAISS found the scheme, graph did not -> add its graph facts
        facts += get_scheme_facts([scheme for scheme in found if scheme not in matched])

    return {"chunks": chunks, "cypher": cypher, "matched": matched, "facts": facts, "table": table}


# --------------------------------------------------
# 4b. ORGANISE: one block per scheme, with its graph facts and page text together
# --------------------------------------------------
def build_context(found, only=None):
    """only = a list of scheme ids, to build blocks for just those schemes."""
    texts = {get_id(chunk): chunk.page_content for chunk in found["chunks"]}
    facts = {row["scheme"]: row for row in found["facts"]}
    # Schemes matched by the graph come first, then the others. dict.fromkeys removes repeats.
    schemes = only or dict.fromkeys(found["matched"] + list(texts) + list(facts))

    blocks = []
    for number, scheme in enumerate(schemes, 1):
        blocks.append(
            f"""--- SCHEME {number}: {scheme}
Matched by the graph search: {"YES" if scheme in found["matched"] else "no"}
Graph facts: {json.dumps(facts.get(scheme, "none"), ensure_ascii=False)}
Page text: {texts.get(scheme, "none")}"""
        )
    return "\n\n".join(blocks)


# --------------------------------------------------
# 4c. ANSWER: give the blocks to the LLM
# --------------------------------------------------
ANSWER_PROMPT = """You are a helpful assistant for farmers. Answer the question about
farming schemes using ONLY the schemes below.

Rules:
- Some schemes below may not be about the question. Ignore those.
- If the question asks which schemes, go through the schemes one by one and list EVERY one
  that fits. The graph search matched {match_count} schemes (marked YES). Include all of them,
  unless the page text clearly shows that one does not fit.
- Take amounts and conditions from the page text. If the graph facts differ, the page text is right.
- If the page gives more than one rate or amount, give all of them.
- Use the scheme name and region exactly as written after "SCHEME".
- If there is a graph table, it was calculated from the whole database. For counting questions,
  answer from the table. Never count the schemes below yourself, because they are only a few of all.
- If the answer is not below, say you could not find it. Do not guess.

Graph table: {table}

{context}

Question: {question}
Answer:"""


# --------------------------------------------------
# 4d. CHECK: an LLM can skip an item in a long list, but code cannot
# --------------------------------------------------
FIX_PROMPT = """This answer to a farmer's question may have left out some schemes.

Question: {question}

Answer so far:
{answer}

Schemes that were left out:
{context}

Write the full answer again. Keep everything that is already there, and add each left-out
scheme that fits the question, in the same style. If one does not fit the question, leave it
out and do not mention it. Use only the information above."""


def find_missing(answer, matched):
    """Return the matched schemes whose name is not in the answer."""

    def simplify(text):  # compare letters and digits only, so commas and spaces don't matter
        return re.sub(r"[^a-z0-9]", "", text.lower())

    # "Seed Village Scheme (Tamil Nadu)" -> "Seed Village Scheme"
    return [scheme for scheme in matched if simplify(scheme.rsplit(" (", 1)[0]) not in simplify(answer)]


def answer_question(question, use_vector=True, use_graph=True):
    """Return the answer, and what was retrieved, so the UI can show it."""
    found = retrieve(question, use_vector, use_graph)
    if not found["chunks"] and not found["facts"] and not found["table"]:
        return {"answer": "I could not find any matching scheme.", "missing": [], **found}

    prompt = ANSWER_PROMPT.format(
        match_count=len(found["matched"]),
        table=json.dumps(found["table"], ensure_ascii=False) if found["table"] else "none",
        context=build_context(found),
        question=question,
    )
    answer = llm.invoke(prompt).content

    # 4d. CHECK: did the LLM leave out a scheme that the graph matched?
    missing = find_missing(answer, found["matched"])
    if missing:
        prompt = FIX_PROMPT.format(
            question=question, answer=answer, context=build_context(found, only=missing)
        )
        answer = llm.invoke(prompt).content
    return {"answer": answer, "missing": missing, **found}


if __name__ == "__main__":
    question = input("Question: ")
    # Ask the same question in three ways, to compare them
    for name, use_vector, use_graph in [
        ("VECTOR ONLY", True, False),
        ("GRAPH ONLY", False, True),
        ("HYBRID", True, True),
    ]:
        result = answer_question(question, use_vector, use_graph)
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        print(f"[{len(result['chunks'])} text chunks, {len(result['facts'])} schemes with graph facts, "
              f"{len(result['matched'])} matched by the graph search]\n")
        if result["missing"]:
            print(f"[left out at first, so the LLM was asked again: {'; '.join(result['missing'])}]\n")
        print(result["answer"])
    driver.close()
