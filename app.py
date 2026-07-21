import streamlit as st
from pypdf import PdfReader
from rag_pipeline import ingest_document, hybrid_search
import os

# Set up the web page title and icon
st.set_page_config(page_title="Enterprise RAG System", page_icon="🚀", layout="wide")

st.title("🛡️ Enterprise Hybrid RAG System")
st.write("Upload business documents, store their semantic embeddings in PostgreSQL, and perform hybrid RRF search.")

# Create two columns layout: Left for uploading, Right for searching
col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Document Ingestion")
    uploaded_file = st.file_uploader("Upload a PDF or TXT document", type=["pdf", "txt"])
    
    if uploaded_file is not None:
        file_name = uploaded_file.name
        
        if st.button("Extract and Ingest into PostgreSQL"):
            with st.spinner("Processing document..."):
                try:
                    # 1. Read document content
                    text_content = ""
                    if file_name.endswith(".pdf"):
                        pdf_reader = PdfReader(uploaded_file)
                        for page in pdf_reader.pages:
                            text_content += page.extract_text() + "\n\n"
                    else:
                        text_content = uploaded_file.read().decode("utf-8")
                    
                    if not text_content.strip():
                        st.error("The document appears to be empty or unscannable.")
                    else:
                        # 2. Feed it into our PostgreSQL + Vector pipeline
                        ingest_document(text_content, file_name)
                        st.success(f"Successfully processed and indexed '{file_name}'!")
                        
                except Exception as e:
                    st.error(f"Failed to ingest document: {e}")

with col2:
    st.header("2. Hybrid Search & Reranking")
    search_query = st.text_input("Enter your search query:", placeholder="What do you want to find?")
    
    if search_query:
        with st.spinner("Searching database..."):
            try:
                # Retrieve top matches using our hybrid RRF search function
                results = hybrid_search(search_query, limit=3)
                
                if not results:
                    st.warning("No matches found. Try ingesting a document first!")
                else:
                    st.success(f"Found {len(results)} matches using Reciprocal Rank Fusion (RRF):")
                    for i, (doc_id, content, source_file, rrf_score) in enumerate(results):
                        with st.container():
                            st.markdown(f"### Result {i+1} (RRF Score: {rrf_score:.4f})")
                            st.caption(f"**Source File:** {source_file} | **ID:** {doc_id}")
                            st.info(content)
                            st.markdown("---")
            except Exception as e:
                st.error(f"Search failed: {e}")
                