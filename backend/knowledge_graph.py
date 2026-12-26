"""Step 3: schemes -> facts (LLM) -> Neo4j graph -> graph search

Try it from the project folder:  python -m backend.knowledge_graph
"""
import json
import re

from langchain_openai import ChatOpenAI
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError
from pydantic import BaseModel, Field

from backend.config import CHAT_MODEL, FACTS_FILE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USERNAME
from backend.vector_store import load_chunks

llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))


# --------------------------------------------------
# 3a. EXTRACT FACTS: the LLM fills in this form for every scheme
# --------------------------------------------------
class SchemeFacts(BaseModel):
    benefits: list[str] = Field(description="Each subsidy, incentive, loan or service with its amount, e.g. 'Rs.3000 for a 20 quintal storage bin'")
    eligibility: list[str] = Field(description="Each rule on who can get it or where, e.g. 'All districts except Chennai'")
    officials: list[str] = Field(description="Job title or office to contact, e.g. 'Assistant Executive Engineer'. One title per item, without the place or level")
    farmer_groups: list[str] = Field(description="Groups named on the page, e.g. 'Women Farmers', 'SC/ST Farmers', 'All Farmers'")
    items: list[str] = Field(description="Things the scheme supports, singular, e.g. 'Tractor', 'Conoweeder', 'Paddy Seed', 'Crop Insurance'")


EXTRACT_PROMPT = """Extract the facts from this farming scheme.
Use only what is written below. Use [] when something is missing.
Write officials, farmer_groups and items in Title Case, and always use the same
name for the same thing. Split "A / B / C" into separate officials, and list all of them.
Copy numbers exactly, together with what they count. If the text gives a choice
("Rs.3000 or 33% of the cost"), keep both parts in one benefit.

{text}"""


def extract_facts():
    """Ask the LLM for the facts of every scheme and save them in facts.json."""
    extractor = llm.with_structured_output(SchemeFacts)
    all_facts = []
    for chunk in load_chunks():
        print("  extracting:", chunk.metadata["scheme"])
        facts = extractor.invoke(EXTRACT_PROMPT.format(text=chunk.page_content))
        # Name and region come from our headings, not from the LLM
        all_facts.append(chunk.metadata | facts.model_dump())
    FACTS_FILE.write_text(json.dumps(all_facts, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------
# 3b. BUILD THE GRAPH: (AgriScheme) -[RELATIONSHIP]-> (other node)
# --------------------------------------------------
# field in facts.json -> (relationship, node label)
# Labels start with "Agri" so they don't mix with older data in the same database.
RELATIONS = {
    "region":        ("IN_REGION", "AgriRegion"),
    "benefits":      ("GIVES_BENEFIT", "AgriBenefit"),
    "eligibility":   ("HAS_RULE", "AgriRule"),
    "officials":     ("CONTACT", "AgriOfficial"),
    "farmer_groups": ("FOR_GROUP", "AgriGroup"),
    "items":         ("SUPPORTS", "AgriItem"),
}


def clean_name(name, field):
    """Same thing -> same text, so it becomes ONE node ("The Joint Director of..." = "Joint Director Of...")."""
    name = " ".join(name.split())
    if field == "officials":
        name = re.sub(r"^The ", "", name, flags=re.IGNORECASE)
        name = re.sub(r"(,| at the | in the ).*", "", name)  # drop the place: ", AED in the District"
    if field in ("officials", "farmer_groups", "items"):
        name = " ".join(word[:1].upper() + word[1:] for word in name.split())
    return name


def build_graph():
    """Load facts.json into Neo4j and return the number of relationships of each type."""
    all_facts = json.loads(FACTS_FILE.read_text(encoding="utf-8"))

    with driver.session() as session:
        # Start clean: remove only the nodes this project created
        for label in ["AgriScheme"] + [label for _, label in RELATIONS.values()]:
            session.run(f"MATCH (n:{label}) DETACH DELETE n").consume()

        for facts in all_facts:
            # Two regions can have a scheme with the same name, so the id uses both
            scheme_id = f"{facts['scheme']} ({facts['region']})"
            session.run("MERGE (s:AgriScheme {id: $id}) SET s.name = $name", id=scheme_id, name=facts["scheme"]).consume()

            for field, (relationship, label) in RELATIONS.items():
                values = facts[field] if isinstance(facts[field], list) else [facts[field]]
                # MERGE = create only if missing, so an official shared by 4 schemes is ONE node
                session.run(
                    f"""
                    MATCH (s:AgriScheme {{id: $id}})
                    UNWIND $names AS name
                    MERGE (n:{label} {{name: name}})
                    MERGE (s)-[:{relationship}]->(n)
                    """,
                    id=scheme_id,
                    names=[clean_name(value, field) for value in values if value.strip()],
                ).consume()

        result = session.run("MATCH (:AgriScheme)-[r]->() RETURN type(r) AS type, count(*) AS count ORDER BY type")
        return [(record["type"], record["count"]) for record in result]


# --------------------------------------------------
# 3c. SEARCH THE GRAPH
#     question -> Cypher that finds the schemes (LLM) -> all facts of those schemes (fixed query)
# --------------------------------------------------
CYPHER_PROMPT = """You write Neo4j Cypher queries that find or count farming schemes.

Graph:
(:AgriScheme {{id, name}})-[:IN_REGION]->(:AgriRegion {{name}})
(:AgriScheme)-[:CONTACT]->(:AgriOfficial {{name}})
(:AgriScheme)-[:FOR_GROUP]->(:AgriGroup {{name}})
(:AgriScheme)-[:SUPPORTS]->(:AgriItem {{name}})

Names that exist in the graph:
{known_names}

Rules:
- Filter with IN and the exact names from the list above.
- Include every name that means what the user asked for, also other spellings and plurals.
- To find schemes, always end with: RETURN DISTINCT s.id AS scheme
- To count or group ("how many", "per region", "most"), return one row per group with the count
  and the scheme names, and do not use the column name "scheme".
- Return only the query, without explanation.

Question: Who do I contact for a power tiller subsidy in Tamil Nadu?
Cypher: MATCH (s:AgriScheme)-[:SUPPORTS]->(i:AgriItem) WHERE i.name IN ["Power Tiller"]
MATCH (s)-[:IN_REGION]->(r:AgriRegion) WHERE r.name IN ["Tamil Nadu"]
RETURN DISTINCT s.id AS scheme

Question: What does the Pledge Loan Scheme give?
Cypher: MATCH (s:AgriScheme) WHERE s.name IN ["Pledge Loan Scheme"]
RETURN DISTINCT s.id AS scheme

Question: How many schemes does each officer handle?
Cypher: MATCH (s:AgriScheme)-[:CONTACT]->(o:AgriOfficial)
RETURN o.name AS officer, count(DISTINCT s) AS number_of_schemes, collect(DISTINCT s.name) AS names
ORDER BY number_of_schemes DESC

Question: {question}
Cypher:"""

# We write this query ourselves, so it always works
FACTS_QUERY = """
MATCH (s:AgriScheme) WHERE s.id IN $ids
RETURN s.id AS scheme,
       [(s)-[:GIVES_BENEFIT]->(n) | n.name] AS benefits,
       [(s)-[:HAS_RULE]->(n) | n.name] AS eligibility,
       [(s)-[:CONTACT]->(n) | n.name] AS officials,
       [(s)-[:FOR_GROUP]->(n) | n.name] AS farmer_groups,
       [(s)-[:SUPPORTS]->(n) | n.name] AS items
ORDER BY scheme
"""


def get_known_names(session):
    """List the names in the graph, so the LLM filters on names that really exist."""
    result = session.run(
        """
        MATCH (n) WHERE n:AgriScheme OR n:AgriRegion OR n:AgriOfficial OR n:AgriGroup OR n:AgriItem
        RETURN labels(n)[0] AS label, collect(DISTINCT n.name) AS names
        """
    )
    return "\n".join(f"{record['label']}: {record['names']}" for record in result)


def get_scheme_facts(scheme_ids):
    """Return everything the graph knows about these schemes."""
    with driver.session(default_access_mode="READ") as session:
        return session.run(FACTS_QUERY, ids=scheme_ids).data()


def search_graph(question):
    """Return three things: the Cypher query the LLM wrote, the facts of the schemes it found,
    and a table (used when the question asks to count something)."""
    # READ mode: Neo4j refuses the query if the LLM tries to change or delete data
    with driver.session(default_access_mode="READ") as session:
        prompt = CYPHER_PROMPT.format(known_names=get_known_names(session), question=question)
        cypher = llm.invoke(prompt).content.replace("```cypher", "").replace("```", "").strip()
        try:
            rows = session.run(cypher).data()
        except Neo4jError as error:  # the LLM wrote a wrong query
            print("Graph search failed:", error)
            rows = []

    if rows and "scheme" not in rows[0]:  # a counting question: the rows are the answer
        return cypher, [], rows
    return cypher, get_scheme_facts([row["scheme"] for row in rows]), []


if __name__ == "__main__":
    cypher, rows, table = search_graph(input("Question: "))
    print(f"\n{cypher}\n")
    for row in table:
        print(row)
    print(f"{len(rows)} schemes found:")
    for row in rows:
        print(f"\n- {row['scheme']}")
        for field in ("benefits", "eligibility", "officials", "farmer_groups", "items"):
            print(f"    {field}: {'; '.join(row[field])}")
    driver.close()
