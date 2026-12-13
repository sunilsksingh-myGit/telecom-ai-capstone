
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import load_knowledge_base, build_chunks, retrieve


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "outputs" / "rag_choice.json"


@st.cache_resource
def load_store():
    """Load the selected RAG configuration and build chunks once."""
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)

    articles, _, _ = load_knowledge_base()
    chunks = build_chunks(articles, config["strategy"])

    return config, chunks


st.title("Telecom Care Console")

if "history" not in st.session_state:
    st.session_state.history = []

config, chunks = load_store()

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)

    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)

    else:
        answer, ranked = retrieve(
            question,
            chunks,
            config["k"],
            config["threshold"],
        )

        outcome = answer

        if answer in (FALLBACK, REFUSAL):
            st.warning(answer)
        else:
            st.success(answer)

    st.session_state.history.append(
        {
            "question": question,
            "outcome": outcome,
        }
    )

st.sidebar.title("Question History")

for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}")
    st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
    st.sidebar.divider()
