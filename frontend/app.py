"""Step 5: Streamlit chat screen. It only shows things; the backend does the work.
 
Run from the project folder:  python -m streamlit run frontend/app.py
"""
import sys
from pathlib import Path
 
import streamlit as st
 
# Let this file import the backend folder
sys.path.append(str(Path(__file__).parent.parent))
from backend.hybrid_rag import answer_question, get_id
 
 
def show_sources(result):
    """Show what each search found, so users can inspect the hybrid retrieval."""
    if result["chunks"]:
        with st.expander(f"📄 Page text: {len(result['chunks'])} schemes"):
            for chunk in result["chunks"]:
                st.markdown(f"**{get_id(chunk)}**")
                st.text(chunk.page_content)
 
    if result["cypher"]:
        summary = "counted" if result["table"] else f"{len(result['matched'])} schemes matched"
        with st.expander(f"🕸️ Knowledge Graph: {summary}"):
            st.caption("Cypher query written by the LLM")
            st.code(result["cypher"], language="cypher")
            if result["table"]:
                st.table(result["table"])
            for row in result["facts"]:
                found_by = "matched by the graph" if row["scheme"] in result["matched"] else "added for a scheme FAISS found"
                st.markdown(f"**{row['scheme']}** ({found_by})")
                for field in ("benefits", "eligibility", "officials", "farmer_groups", "items"):
                    if row[field]:
                        st.markdown(f"- {field}: {'; '.join(row[field])}")
 
    if result["missing"]:
        st.caption(f"Left out at first, so the LLM was asked again: {'; '.join(result['missing'])}")
 
 
st.set_page_config(page_title="TN Agri Schemes Chatbot", page_icon="🌾")
st.title("🌾 TN Agri Schemes Chatbot")
st.caption("Hybrid RAG on the TNAU paddy schemes page. The page is old, so check amounts with the office before you apply.")
 
# --------------------------------------------------
# 5a. SIDEBAR: the toggles
# --------------------------------------------------
with st.sidebar:
    st.header("Retrieval settings")
    use_vector = st.toggle("Vector search (FAISS)", value=True, help="Finds page text with a similar meaning")
    use_graph = st.toggle("Knowledge Graph (Neo4j)", value=True, help="Finds schemes by their connections")
    show = st.toggle("Show sources", value=True, help="Shows what each search found")
 
    mode = {(True, True): "Hybrid", (True, False): "Vector only", (False, True): "Graph only"}.get((use_vector, use_graph))
    if mode:
        st.info(f"Mode: {mode}")
    else:
        st.warning("Turn on at least one search.")
 
    if st.button("Clear chat"):
        st.session_state.messages = []
 
# --------------------------------------------------
# 5b. CHAT HISTORY: Streamlit reruns this file on every click,
#     so old messages are kept in session_state and drawn again
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
 
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if show and "result" in message:
            st.caption(f"Mode: {message['mode']}")
            show_sources(message["result"])
 
# --------------------------------------------------
# 5c. NEW QUESTION
# --------------------------------------------------
question = st.chat_input("Ask about a scheme, subsidy or officer", disabled=mode is None)
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
 
    with st.chat_message("assistant"), st.spinner("Searching..."):
        try:
            result = answer_question(question, use_vector, use_graph)
        except Exception as error:  # e.g. Neo4j Aura is paused
            st.error(f"Something went wrong: {error}")
            st.stop()
 
    st.session_state.messages.append(
        {"role": "assistant", "text": result["answer"], "mode": mode, "result": result}
    )
    st.rerun()  # draw the new answer through 5b
 