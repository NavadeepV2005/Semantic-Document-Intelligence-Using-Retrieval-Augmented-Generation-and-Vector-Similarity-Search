import os
from typing import List

import streamlit as st
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_community.vectorstores import FAISS


# Model names can be changed without editing the application.
DEFAULT_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash")
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
)


st.set_page_config(
    page_title="Document Genie",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Document Genie")
st.write(
    "Ask questions about your PDF documents. Answers are grounded in retrieved "
    "passages and include document and page references."
)


def get_api_key() -> str:
    """Read the API key from Streamlit secrets, environment, or user input."""
    try:
        secret_key = st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        secret_key = ""

    return (
        secret_key
        or os.getenv("GOOGLE_API_KEY", "")
        or st.session_state.get("api_key_input", "")
    )


def extract_pdf_pages(pdf_files) -> List[Document]:
    """Extract each PDF page as a Document while preserving citation metadata."""
    documents = []

    for uploaded_file in pdf_files:
        try:
            reader = PdfReader(uploaded_file)
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_number,
                            },
                        )
                    )
        except Exception as exc:
            raise ValueError(
                f"Could not read '{uploaded_file.name}'. "
                "Check that it is a valid, readable PDF."
            ) from exc

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def create_vector_store(chunks: List[Document], api_key: str) -> FAISS:
    embeddings = GoogleGenerativeAIEmbeddings(
        model=DEFAULT_EMBEDDING_MODEL,
        google_api_key=api_key,
    )
    return FAISS.from_documents(chunks, embeddings)


def retrieve_sources(question: str, vector_store: FAISS, k: int = 4):
    return vector_store.similarity_search(question, k=k)


def generate_answer(question: str, source_documents, api_key: str) -> str:
    model = ChatGoogleGenerativeAI(
        model=DEFAULT_CHAT_MODEL,
        temperature=0.2,
        google_api_key=api_key,
    )

    context_parts = []
    for source_number, document in enumerate(source_documents, start=1):
        filename = document.metadata.get("source", "Unknown document")
        page_number = document.metadata.get("page", "Unknown")
        context_parts.append(
            f"[S{source_number}] File: {filename} | Page: {page_number}\n"
            f"{document.page_content}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a careful PDF question-answering assistant.

Use only the CONTEXT below to answer the QUESTION.
If the context does not contain the answer, say:
"The answer is not available in the uploaded documents."

CITATION RULES:
- Cite factual claims using the source labels exactly as provided, such as [S1].
- Only cite source labels that appear in the context.
- Do not invent document names, page numbers, quotations, or citations.
- If multiple sources support the answer, cite each relevant source.
- Clearly say when the documents do not provide enough information.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = model.invoke(prompt)
    content = response.content

    if isinstance(content, str):
        return content

    # Handle providers that return a list of content blocks.
    return "\n".join(
        block.get("text", str(block))
        if isinstance(block, dict)
        else str(block)
        for block in content
    )


def show_sources(source_documents):
    st.markdown("#### Retrieved source passages")
    for source_number, document in enumerate(source_documents, start=1):
        filename = document.metadata.get("source", "Unknown document")
        page_number = document.metadata.get("page", "Unknown")
        with st.expander(f"[S{source_number}] {filename} — Page {page_number}"):
            st.write(document.page_content)


# Session state keeps the vector store and conversation during Streamlit reruns.
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []


with st.sidebar:
    st.header("Document setup")
    st.text_input(
        "Google Gemini API key",
        type="password",
        key="api_key_input",
        help="Alternatively, set GOOGLE_API_KEY as an environment variable "
             "or in Streamlit secrets.",
    )

    uploaded_pdfs = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
    )

    process_clicked = st.button(
        "Process documents",
        type="primary",
        disabled=not uploaded_pdfs,
        use_container_width=True,
    )

    st.caption(
        f"Chat model: {DEFAULT_CHAT_MODEL}\n\n"
        f"Embedding model: {DEFAULT_EMBEDDING_MODEL}"
    )

    if st.button("Clear documents and chat", use_container_width=True):
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        st.session_state.processed_files = []
        st.rerun()


if process_clicked:
    api_key = get_api_key()

    if not api_key:
        st.sidebar.error("Enter your Google Gemini API key first.")
    else:
        try:
            with st.spinner("Extracting pages, creating chunks, and indexing..."):
                page_documents = extract_pdf_pages(uploaded_pdfs)

                if not page_documents:
                    raise ValueError(
                        "No extractable text was found. The PDFs may be scanned "
                        "images; OCR support is not included in this version."
                    )

                chunks = split_documents(page_documents)
                if not chunks:
                    raise ValueError("No text chunks could be created.")

                st.session_state.vector_store = create_vector_store(
                    chunks, api_key
                )
                st.session_state.chat_history = []
                st.session_state.processed_files = [
                    pdf.name for pdf in uploaded_pdfs
                ]

            st.success(
                f"Processed {len(page_documents)} text pages into "
                f"{len(chunks)} chunks."
            )
        except Exception as exc:
            st.error(f"Document processing failed: {exc}")


if st.session_state.vector_store is None:
    st.info("Upload one or more text-based PDFs and select **Process documents**.")
else:
    st.success(
        "Ready to answer questions about: "
        + ", ".join(st.session_state.processed_files)
    )

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                show_sources(message["sources"])

    question = st.chat_input("Ask a question about your uploaded PDFs")

    if question:
        st.session_state.chat_history.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            api_key = get_api_key()
            try:
                with st.spinner("Retrieving passages and generating an answer..."):
                    retrieved_documents = retrieve_sources(
                        question, st.session_state.vector_store, k=4
                    )
                    answer = generate_answer(
                        question, retrieved_documents, api_key
                    )

                st.markdown(answer)
                show_sources(retrieved_documents)

                # Store source content and metadata so citations remain visible
                # when Streamlit reruns the application.
                saved_sources = retrieved_documents
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": saved_sources,
                    }
                )
            except Exception as exc:
                st.error(f"Could not answer this question: {exc}")
                st.caption(
                    "Check your API key, model availability, internet "
                    "connection, and installed package versions."
                )
