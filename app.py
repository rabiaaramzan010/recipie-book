import json
import re
from pathlib import Path

import faiss
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).parent  # folder of this file in the repo


@st.cache_resource  # load once, not on every click
def load():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(str(HERE / "index.faiss"))
    chunks = json.loads((HERE / "chunks.json").read_text(encoding="utf-8"))
    return model, index, chunks


model, index, chunks = load()
client = Groq(api_key=st.secrets["GROQ_API_KEY"])


def search(question, k=3):
    q = model.encode([question], normalize_embeddings=True)
    _, ids = index.search(q, min(k, len(chunks)))
    return [chunks[i] for i in ids[0]]


def ask(question):
    hits = search(question)
    context = "\n\n".join(f"[{n}]\n{c['text']}" for n, c in enumerate(hits, 1))

    prompt = f"""Answer using ONLY the recipes below.
If the answer is not there, reply exactly: Not in the book
Otherwise, end with a last line like: SOURCE: 1
(the number of the recipe you used)

{context}

Question: {question}"""

    reply = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        reasoning_effort="low",
    ).choices[0].message.content.strip()

    if "not in the book" in reply.lower():
        return "Not in the book", []

    # page number comes from our data, not from the model
    answer, _, source = reply.partition("SOURCE:")
    used = [hits[int(x) - 1] for x in re.findall(r"\d+", source) if 0 < int(x) <= len(hits)]
    return answer.strip(), used


st.title("📖 Recipe Book")
question = st.text_input("Ask about a recipe")

if st.button("Ask") and question.strip():
    with st.spinner("Searching the book..."):
        answer, used = ask(question)
    st.write(answer)
    for c in used:
        st.caption(f"{c['title']}: page {c['page']}")
