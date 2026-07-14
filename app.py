"""Streamlit UI for Part B: enter a natural language query, see top-k matching images.

Thin presentation layer over retriever/search.py -- no retrieval logic lives
here, it just calls Retriever.search() and renders the results.

Run with:
    streamlit run app.py
"""

import os

import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from retriever.query_parser import parse_query
from retriever.search import Retriever

load_dotenv()

st.set_page_config(page_title="Fashion Retrieval", page_icon="👕", layout="wide")

EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]


@st.cache_resource(show_spinner="Loading FashionCLIP and connecting to the index...")
def get_retriever():
    return Retriever()


st.title("👕 Fashion Retrieval")
st.caption(
    "Segment garments, tag color + type per region, embed with FashionCLIP -- "
    "then parse the query and enforce compositional (color, garment) binding at search time."
)

with st.sidebar:
    st.header("Query settings")
    k = st.slider("Number of results (k)", min_value=1, max_value=20, value=5)
    st.markdown("**Assignment eval queries**")
    for q in EVAL_QUERIES:
        if st.button(q, use_container_width=True):
            st.session_state["query"] = q

query = st.text_input(
    "Describe the outfit you're looking for",
    value=st.session_state.get("query", ""),
    placeholder="e.g. A red tie and a white shirt in a formal setting.",
)

search_clicked = st.button("Search", type="primary")

if search_clicked or query:
    if not query.strip():
        st.warning("Enter a query first.")
        st.stop()

    retriever = get_retriever()
    with st.spinner("Searching..."):
        results = retriever.search(query, k=k)

    parsed = parse_query(query)

    st.subheader("Parsed query")
    cols = st.columns(3)
    cols[0].metric("Color-garment pairs", len(parsed["pairs"]) or "none")
    cols[1].metric("Environment", parsed["environment"] or "—")
    cols[2].metric("Formality", parsed["formality"] or "—")
    if parsed["pairs"]:
        st.write(", ".join(f"{p['color']} {p['garment']}" for p in parsed["pairs"]))
    if not parsed["pairs"] and parsed["environment"] is None and parsed["formality"] is None:
        st.info("No vocab terms matched -- ranking by embedding similarity alone.")

    st.subheader(f"Top {len(results)} results")
    num_cols = 5
    rows = [results[i : i + num_cols] for i in range(0, len(results), num_cols)]
    for row in rows:
        cols = st.columns(num_cols)
        for col, result in zip(cols, row):
            with col:
                if os.path.exists(result["filepath"]):
                    col.image(Image.open(result["filepath"]), use_container_width=True)
                else:
                    col.warning("Image file missing")
                col.markdown(f"**score: {result['score']:.3f}**")
                b = result["breakdown"]
                if "attribute_score" in b:
                    col.caption(
                        f"embed={b['embedding_similarity']:.2f} · "
                        f"attr={b['attribute_score']:.2f} · "
                        f"env={b['environment_score']:.2f} · "
                        f"formality={b['formality_score']:.2f}"
                    )
                else:
                    col.caption(f"embed={b['embedding_similarity']:.2f} (fallback: embedding only)")
                regions_str = ", ".join(
                    f"{r['garment']}={r['color']}" for r in result["regions"]
                )
                col.caption(regions_str or "no regions")
                col.caption(f"{result['environment']} · {result['formality']}")
