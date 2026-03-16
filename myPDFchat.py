import os
import tempfile
import time

import streamlit as st
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
# Update this line to use langchain_classic
from langchain_classic.chains.retrieval_qa.base import RetrievalQA


st.set_page_config(
    page_title="PDF Insight Engine",
    page_icon=":zap:",
    layout="wide",
)
st.header(":page_facing_up: PDF Insight Engine")
st.subheader("Extract insights from any PDF in seconds.")

api_key = st.sidebar.text_input(
    "OpenAI API Key",
    type="password",
    value=os.getenv("OPENAI_API_KEY", ""),
    help="You can also set OPENAI_API_KEY as an environment variable.",
)

if not api_key:
    st.info("Enter your OpenAI API key in the sidebar to enable PDF processing and chat.")
    st.stop()

os.environ["OPENAI_API_KEY"] = api_key

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if uploaded_file is not None:
    with st.spinner("Analyzing document structure..."):
        # Save uploaded file to a temporary location for PyPDFLoader
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_pdf_path = tmp_file.name

        try:
            loader = PyPDFLoader(temp_pdf_path)
            documents = loader.load()

            if not documents:
                st.error("No readable text found in the PDF.")
            else:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=150,
                )
                chunks = splitter.split_documents(documents)

                embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    api_key=api_key,
                )
                vectorstore = FAISS.from_documents(chunks, embeddings)
                success_msg = st.empty()
                success_msg.success("Document indexed successfully!")
                time.sleep(3)
                success_msg.empty()
                retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

                llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=0,
                    api_key=api_key,
                )
                qa_chain = RetrievalQA.from_chain_type(
                    llm=llm,
                    chain_type="stuff",
                    retriever=retriever,
                    return_source_documents=True,
                )

                st.session_state.qa_chain = qa_chain
        finally:
            if os.path.exists(temp_pdf_path):
                os.remove(temp_pdf_path)

question = st.text_input("Ask a question about the PDF")

if question:
    if st.session_state.qa_chain is None:
        st.warning("Upload and process a PDF first.")
    else:
        with st.spinner("Thinking..."):
            result = st.session_state.qa_chain.invoke({"query": question})
            answer = result.get("result", "No answer returned.")
            sources = result.get("source_documents", [])

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Sources"):
            if not sources:
                st.write("No source chunks returned.")
            else:
                for i, doc in enumerate(sources, start=1):
                    page_num = doc.metadata.get("page", "Unknown")
                    st.markdown(f"**Source {i}** (Page: {page_num})")
                    st.write(doc.page_content[:800] + ("..." if len(doc.page_content) > 800 else ""))
