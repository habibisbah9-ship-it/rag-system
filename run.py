import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

load_dotenv()
st.title("AI Knowledge Assistant")
uploaded_file = st.file_uploader("PDF upload karo", type=["pdf"])
if uploaded_file:
    save_path = f"documents/{uploaded_file.name}"
    with open(save_path, "wb") as f:
        f.write(uploaded_file.read())
    docs = PyPDFLoader(save_path).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings, persist_directory="chroma_db")
    st.success(f"{len(chunks)} chunks store ho gaye!")
    question = st.text_input("Apna sawal likho:")
    if question:
        retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"), temperature=0)
        prompt = PromptTemplate(template="Context:{context}\nSawal:{question}\nJawab:", input_variables=["context", "question"])
        def fmt(d):
            return "\n".join(x.page_content for x in d)
        chain = ({"context": retriever | fmt, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())
        st.write(chain.invoke(question))