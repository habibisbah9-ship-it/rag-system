import streamlit as st
import os
from ingest import load_and_chunk, store_in_pinecone
from rag_chain import build_chain

st.set_page_config(page_title="AI Knowledge Assistant", layout="centered")
st.title("📚 AI Knowledge Assistant")
st.caption("Apna document upload karo aur koi bhi sawal pucho!")

uploaded_file = st.file_uploader("📄 PDF ya TXT upload karo", type=["pdf", "txt"])

if uploaded_file:
    save_path = f"documents/{uploaded_file.name}"
    with open(save_path, "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("📦 Document process ho raha hai..."):
        chunks = load_and_chunk(save_path)
        store_in_pinecone(chunks)

    st.success(f"✅ {len(chunks)} chunks store ho gaye!")

    st.divider()
    question = st.text_input("💬 Apna sawal likho:")

    if question:
        with st.spinner("🤖 Jawab dhundh raha hai..."):
            chain, retriever = build_chain()
            answer = chain.invoke(question)
            docs = retriever.invoke(question)

        st.subheader("🤖 Jawab:")
        st.write(answer)

        st.subheader("📚 Sources:")
        for doc in docs:
            with st.expander(f"📄 {doc.metadata.get('source_file', 'Source')}"):
                st.write(doc.page_content)