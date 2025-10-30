import streamlit as st
import os

# Add this after your imports
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False

if not st.session_state.data_loaded:
    # Your data loading code here
    st.session_state.data_loaded = True

# Set environment variables first
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

torch.set_num_threads(1)

# Import your RAG functions
try:
    from NiajaCriminalLaw import rag_advanced, rag_retriever, llm
except ImportError as e:
    st.error(f"❌ Could not import RAG functions: {e}")
    st.stop()

# Simple and clean Streamlit app
st.set_page_config(
    page_title="⚖️ Law School 0.1",
    page_icon="⚖️",
    layout="centered"
)

# Clean CSS styling
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #1a237e;
        margin-bottom: 2rem;
    }
    .question-box {
        background: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #1a237e;
        margin: 1rem 0;
    }
    .answer-box {
        background: #e8f5e8;
        color: #000000;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2e7d32;
        margin: 1rem 0;
    }
    .source-badge {
        background: #bbdefb;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        font-size: 0.8rem;
        margin: 0.2rem;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<h1 class="main-title">⚖️ Law School 0.1</h1>', unsafe_allow_html=True)
st.markdown("**Your simple legal research assistant**")

# Main content - very simple
question = st.text_area(
    "**Ask your legal question (criminal law for now):**",
    placeholder="e.g., What constitutes murder under Nigerian law?",
    height=100
)

if st.button("🔍 Get Legal Answer", type="primary", use_container_width=True):
    if question.strip():
        with st.spinner("🔍 Generating a legal response..."):
            try:
                result = rag_advanced(
                    query=question,
                    retriever=rag_retriever,
                    llm=llm,
                    top_k=8,
                    min_score=0.4
                )

                # Display answer
                st.markdown("### 📝 Legal Analysis")
                st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

                # Display sources
                if result['sources']:
                    st.markdown("### 📚 Sources Used")
                    for source in result['sources']:
                        st.markdown(
                            f'<span class="source-badge">{source["label"]}: {source["title"]} (Score: {source["score"]})</span>',
                            unsafe_allow_html=True)

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    else:
        st.warning("⚠️ Please enter a legal question")

# Simple footer
st.markdown("---")
st.markdown("🏛️ Built by Fawole Joshua Ajibola")