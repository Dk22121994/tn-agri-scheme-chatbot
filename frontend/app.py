"""Step 5: Streamlit chat screen. It only shows things; the backend does the work.

Run from the project folder:  python -m streamlit run frontend/app.py

style.css = the look, hero.svg = the banner drawing, season_calendar.py = the sowing calendar
"""
import base64
import sys
from collections import Counter
from pathlib import Path

import streamlit as st
from season_calendar import calendar_html, seasons_now

# Let this file import the backend folder
FRONTEND_DIR = Path(__file__).parent
sys.path.append(str(FRONTEND_DIR.parent))
from backend.hybrid_rag import answer_question, get_id
from backend.vector_store import load_chunks

# Cards on the first screen: icon, title, question to ask
TOPICS = [
    ("🌾", "Seeds and storage", "What is the subsidy for a seed storage bin?"),
    ("🚜", "Farm machinery", "How can I get help to buy a tractor?"),
    ("💧", "Water and pumpsets", "What is the subsidy to replace an old pumpset?"),
    ("🌱", "SRI paddy", "Which schemes support the conoweeder?"),
    ("🛡️", "Crop insurance", "Which schemes give crop insurance?"),
    ("🧑‍💼", "Who to meet", "Which schemes do I contact the Joint Director of Agriculture for?"),
]

AVATARS = {"user": "🧑‍🌾", "assistant": "🌾"}


@st.cache_data
def load_look():
    """Read style.css and put the banner drawing inside it."""
    drawing = base64.b64encode((FRONTEND_DIR / "hero.svg").read_bytes()).decode()
    css = (FRONTEND_DIR / "style.css").read_text(encoding="utf-8")
    return f"<style>:root {{ --hero: url(data:image/svg+xml;base64,{drawing}); }}\n{css}</style>"


@st.cache_data
def count_regions():
    """How many schemes each region has, for the sidebar."""
    return Counter(chunk.metadata["region"] for chunk in load_chunks())


def ask_box():
    return st.chat_input("Ask about a scheme, subsidy or officer", disabled=not mode)


def show_banner(small):
    st.html(
        f"""<div class="hero{" small" if small else ""}">
        <h1>Find the right scheme for your farm</h1>
        <p>Ask about subsidies, seeds, machinery and which officer to meet.
        Answers come from the TNAU paddy schemes page.</p></div>"""
    )


def show_start_screen():
    """Question box, topic cards and the sowing calendar. Returns the question asked."""
    asked = ask_box()
    st.subheader("What do you need help with?")
    for start in range(0, len(TOPICS), 3):
        for number, column in enumerate(st.columns(3), start):
            icon, title, question = TOPICS[number]
            if column.button(f"{icon} **{title}**  \n{question}", key=f"topic{number}", width="stretch"):
                asked = question

    st.subheader("Paddy sowing calendar for Tamil Nadu")
    seasons = seasons_now()
    st.write(f"Sow now: **{'; '.join(seasons)}**" if seasons else "No paddy season is sown this month.")
    st.html(calendar_html())
    st.caption("Source: [TNAU Agritech Portal](https://agritech.tnau.ac.in/expert_system/paddy/season.html). "
               "Seasons differ by district, so confirm with your local office.")
    return asked


def show_sources(result):
    """Show what each search found, so users can inspect the hybrid retrieval."""
    if result["chunks"]:
        with st.expander(f"📄 Page text: {len(result['chunks'])} schemes"):
            for chunk in result["chunks"]:
                st.markdown(f"**{get_id(chunk)}** (found by {', '.join(result['found_by'][get_id(chunk)])})")
                st.text(chunk.page_content)

    if result["cypher"]:
        summary = "counted" if result["table"] else f"{len(result['matched'])} schemes matched"
        with st.expander(f"🕸️ Knowledge Graph: {summary}"):
            st.caption("Cypher query written by the LLM")
            st.code(result["cypher"], language="cypher")
            if result["table"]:
                st.table(result["table"])
            for row in result["facts"]:
                found_by = "matched by the graph" if row["scheme"] in result["matched"] else "added for a scheme the text search found"
                st.markdown(f"**{row['scheme']}** ({found_by})")
                for field in ("benefits", "eligibility", "officials", "farmer_groups", "items"):
                    if row[field]:
                        st.markdown(f"- {field}: {'; '.join(row[field])}")

    if result["missing"]:
        st.caption(f"Left out at first, so the LLM was asked again: {'; '.join(result['missing'])}")


st.set_page_config(page_title="TN Agri Schemes", page_icon="🌾", layout="wide")
st.html(load_look())

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# 5a. SIDEBAR: the toggles
# --------------------------------------------------
with st.sidebar:
    st.title("🌾 TN Agri Schemes")
    st.subheader("How to search")
    use_vector = st.toggle("Vector search (FAISS)", value=True, help="Finds page text with a similar meaning")
    use_bm25 = st.toggle("Keyword search (BM25)", value=True, help="Finds page text with the same words")
    use_graph = st.toggle("Knowledge Graph (Neo4j)", value=True, help="Finds schemes by their connections")
    show = st.toggle("Show sources", value=True, help="Shows what each search found")

    searches = [name for name, on in [("FAISS", use_vector), ("BM25", use_bm25), ("Neo4j", use_graph)] if on]
    mode = f"Hybrid ({' + '.join(searches)})" if len(searches) > 1 else "".join(f"{name} only" for name in searches)
    if mode:
        st.success(f"Mode: {mode}")
    else:
        st.warning("Turn on at least one search.")

    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []

    regions = count_regions()
    st.subheader(f"{regions.total()} schemes inside")
    bars = "".join(
        f'<div><span>{name}</span><b>{count}</b><i style="--w:{100 * count / max(regions.values()):.0f}%"></i></div>'
        for name, count in regions.items()
    )
    st.html(f'<div class="regions">{bars}</div>')
    st.caption("The source page is old. Check amounts with the office before you apply.")

# --------------------------------------------------
# 5b. CHAT HISTORY: Streamlit reruns this file on every click,
#     so old messages are kept in session_state and drawn again
# --------------------------------------------------
show_banner(small=bool(st.session_state.messages))
if not st.session_state.messages:
    with st.container():  # inside a container, the question box stays under the banner
        question = show_start_screen()

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["text"])
        if show and "result" in message:
            st.caption(f"Mode: {message['mode']}")
            show_sources(message["result"])

# --------------------------------------------------
# 5c. NEW QUESTION
# --------------------------------------------------
if st.session_state.messages:
    question = ask_box()  # during a chat, the question box stays at the bottom

if question and mode:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]), st.spinner("Searching the schemes..."):
        try:
            result = answer_question(question, use_vector, use_bm25, use_graph)
        except Exception as error:  # e.g. Neo4j Aura is paused
            st.error(f"Something went wrong: {error}")
            st.session_state.messages.pop()  # forget the failed question, so it is not shown twice
            st.stop()

    st.session_state.messages.append(
        {"role": "assistant", "text": result["answer"], "mode": mode, "result": result}
    )
    st.rerun()  # draw the new answer through 5b
