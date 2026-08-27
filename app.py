"""Streamlit UI:  streamlit run app.py"""

import streamlit as st

import config
from src.qa import answer
from src.store import get_collection

st.set_page_config(page_title="Study Assistant", page_icon="ANS", layout="centered")
st.title("Study Assistant")
st.caption("Answers come only from the PDFs you indexed, with page citations.")


@st.cache_resource
def load_collection():
    return get_collection()


with st.sidebar:
    st.subheader("Setup")
    st.write(f"**Backend:** `{config.LLM_BACKEND}`")
    st.write(f"**Model:** `{config.OLLAMA_MODEL if config.LLM_BACKEND == 'ollama' else config.GEMINI_MODEL}`")
    top_k = st.slider("Chunks retrieved", 1, 10, config.TOP_K)
    st.divider()
    st.write("Add PDFs to `data/pdfs/`, then run `python ingest.py`.")

try:
    collection = load_collection()
    count = collection.count()
except Exception as e:
    st.error(f"Couldn't open the index: {e}")
    st.stop()

if count == 0:
    st.warning("Nothing indexed yet. Put PDFs in `data/pdfs/` and run `python ingest.py`.")
    st.stop()

st.info(f"{count} chunks indexed.")

question = st.text_input("Ask something from your notes",
                         placeholder="e.g. what does the bias-variance tradeoff mean?")

if question:
    with st.spinner("Retrieving and answering ..."):
        try:
            text, hits = answer(collection, question, top_k=top_k)
        except Exception as e:
            st.error(str(e))
            st.stop()

    st.markdown("### Answer")
    st.write(text)

    st.markdown("### Sources")
    for i, h in enumerate(hits, start=1):
        with st.expander(f"[{i}] {h['source']} - page {h['page']} "
                         f"(distance {h['distance']:.3f})"):
            st.write(h["text"])
