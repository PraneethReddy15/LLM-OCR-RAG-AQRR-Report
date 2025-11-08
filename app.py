import streamlit as st
import os
import json
import numpy as np
import faiss
from openai import OpenAI
from dotenv import load_dotenv
from preprocess import process_pdfs
from indexing import build_index_from_jsons

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBED_MODEL = "text-embedding-3-large"
CHAT_MODEL = "gpt-4o-mini"

st.set_page_config(page_title="Company PDF Chatbot", layout="wide")

st.title("📊 Company Data Chatbot")
st.write("Upload your company PDFs, and then chat with the data!")

train_dir = "data/train_pdfs"
processed_dir = "data/processed_jsons"
index_path = "data/faiss.index"

# Step 1: Process PDFs if not already done
if st.button("📥 Process and Build Index"):
    with st.spinner("Extracting text and building embeddings..."):
        processed_jsons = process_pdfs(train_dir, processed_dir)
        index, docs = build_index_from_jsons(processed_jsons, index_path)
        with open("data/docs.json", "w") as f:
            json.dump(docs, f)
    st.success("✅ Index built successfully!")

# Step 2: Load index and docs
if os.path.exists(index_path):
    idx = faiss.read_index(index_path)
    with open("data/docs.json", "r") as f:
        docs = json.load(f)
else:
    st.warning("⚠️ Please process PDFs and build the index first.")
    st.stop()

# Step 3: Chat Interface
st.subheader("💬 Chat with your data")

user_query = st.text_input("Ask a question about the company:")
if st.button("Ask") and user_query:
    with st.spinner("Generating response..."):
        # Embed query
        q_emb = client.embeddings.create(model=EMBED_MODEL, input=[user_query])
        qvec = np.array(q_emb.data[0].embedding, dtype="float32").reshape(1, -1)
        
        # Retrieve top results
        D, I = idx.search(qvec, k=3)
        context = "\n\n".join([docs[i] for i in I[0]])

        # Generate LLM answer
        messages = [
            {"role": "system", "content": "You are a financial analyst chatbot that answers based on company documents."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{user_query}"}
        ]

        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            max_tokens=700,
            temperature=0.0
        )
        answer = response.choices[0].message.content

        st.success(answer)
