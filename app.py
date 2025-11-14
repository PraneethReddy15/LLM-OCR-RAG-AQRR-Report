import streamlit as st
import os
import json
import numpy as np
import faiss
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from preprocess import process_pdfs
from indexing import build_index_from_jsons

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Models
EMBED_MODEL = "text-embedding-3-large"
BASE_CHAT_MODEL = "gpt-4o-mini"      # Your primary model
EVAL_CHAT_MODEL = "gpt-4o"           # Comparison model

# Streamlit UI
st.set_page_config(page_title="Company PDF Chatbot", layout="wide")
st.title("Company Data Chatbot")
st.write("Upload your company PDFs and chat with the extracted data!")

# Directories
train_dir = "data/train_pdfs"
processed_dir = "data/processed_jsons"
index_path = "data/faiss.index"
testcase_dir = "data/testcases"


# -----------------------------
# Helper Functions
# -----------------------------
def get_llm_answer(model_name, context: str, question: str) -> str:
    """Generate answer from a given LLM model"""
    messages = [
        {"role": "system", "content": "You are a financial analyst chatbot that answers strictly from the provided financial document context."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=700,
        temperature=0.0
    )
    return response.choices[0].message.content


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def text_similarity(text1: str, text2: str) -> float:
    """Embed two answers → compute cosine similarity"""
    emb = client.embeddings.create(
        model=EMBED_MODEL,
        input=[text1, text2]
    )
    v1 = np.array(emb.data[0].embedding, dtype="float32")
    v2 = np.array(emb.data[1].embedding, dtype="float32")
    return cosine_similarity(v1, v2)


# -----------------------------
# Build / Load Index
# -----------------------------
if st.button("Process and Build Index"):
    with st.spinner("Processing PDFs and building FAISS index..."):
        processed_jsons = process_pdfs(train_dir, processed_dir)
        index, docs = build_index_from_jsons(processed_jsons, index_path)

        with open("data/docs.json", "w") as f:
            json.dump(docs, f)

    st.success("Index successfully created!")


# Load index
if os.path.exists(index_path):
    idx = faiss.read_index(index_path)
    with open("data/docs.json", "r") as f:
        docs = json.load(f)
else:
    st.warning("Please process PDFs first before chatting or testing.")
    st.stop()


# -----------------------------
# Chat Interface (Single Query)
# -----------------------------
st.subheader("Chat with Document")

user_query = st.text_input("Enter your question:")

if st.button("Ask") and user_query:
    with st.spinner("Generating answer..."):
        # Embed query
        q_emb = client.embeddings.create(model=EMBED_MODEL, input=[user_query])
        qvec = np.array(q_emb.data[0].embedding, dtype="float32").reshape(1, -1)

        # Retrieve context
        D, I = idx.search(qvec, k=3)
        context = "\n\n".join([docs[i] for i in I[0]])

        # Get model answer
        answer = get_llm_answer(BASE_CHAT_MODEL, context, user_query)

        st.success(answer)


# -----------------------------
# Batch Testcase Evaluation
# -----------------------------
st.markdown("---")
st.subheader("Run Testcases Against Two LLMs")

# Load available testcase files
if not os.path.exists(testcase_dir):
    os.makedirs(testcase_dir)

test_files = [f for f in os.listdir(testcase_dir) if f.endswith(".json")]

if len(test_files) == 0:
    st.warning("No testcase files found in data/testcases/. Please add a JSON file there.")
else:
    selected_file = st.selectbox("Choose a testcase JSON file:", test_files)

    threshold = st.slider(
        "Similarity threshold for PASS (0–1)",
        0.0, 1.0, 0.85, 0.01
    )

    if st.button("Run Testcases"):
        file_path = os.path.join(testcase_dir, selected_file)
        testcases = json.load(open(file_path))

        results = []
        passed = 0
        total = len(testcases)

        prog = st.progress(0)

        # Iterate testcases
        for idx_tc, case in enumerate(testcases):
            question = (
                case.get("question") or
                case.get("query") or
                case.get("prompt")
            )

            if not question:
                continue

            # Retrieve context
            q_emb = client.embeddings.create(model=EMBED_MODEL, input=[question])
            qvec = np.array(q_emb.data[0].embedding, dtype="float32").reshape(1, -1)

            D, I = idx.search(qvec, k=3)
            context = "\n\n".join([docs[i] for i in I[0]])

            # Get answers from both models
            base_ans = get_llm_answer(BASE_CHAT_MODEL, context, question)
            eval_ans = get_llm_answer(EVAL_CHAT_MODEL, context, question)

            # Similarity
            sim = text_similarity(base_ans, eval_ans)
            pass_flag = sim >= threshold
            if pass_flag:
                passed += 1

            results.append({
                "id": case.get("id", idx_tc + 1),
                "question": question,
                "base_model": BASE_CHAT_MODEL,
                "base_answer": base_ans,
                "eval_model": EVAL_CHAT_MODEL,
                "eval_answer": eval_ans,
                "similarity": round(sim, 4),
                "passed": pass_flag
            })

            prog.progress((idx_tc + 1) / total)

        # Display metrics
        fail = total - passed
        pass_pct = (passed / total) * 100
        fail_pct = 100 - pass_pct

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Testcases Passed", f"{passed}/{total}", f"{pass_pct:.1f}%")
        with col2:
            st.metric("Testcases Failed", f"{fail}/{total}", f"{fail_pct:.1f}%")

        # Display table
        st.write("### Detailed Results")
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True)
