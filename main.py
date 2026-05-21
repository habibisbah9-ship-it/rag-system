from ingest import load_and_chunk, store_in_pinecone
from rag_chain import build_chain

# Step 1: Document load karo
chunks = load_and_chunk("documents/Management-Stephen.P Robbins.pdf")

# Step 2: Pinecone mein store karo
store_in_pinecone(chunks)

# Step 3: Chain banao
chain = build_chain()

# Step 4: Sawal pucho
sawal = "Meri top skills kya hain?"
result = chain.invoke({"query": sawal})

print("\n🤖 Jawab:", result["result"])
print("\n📚 Sources:")
for doc in result["source_documents"]:
    print(f"  → {doc.metadata.get('source_file')} | {doc.page_content[:100]}...")