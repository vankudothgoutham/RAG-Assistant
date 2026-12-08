import tempfile
import streamlit as st

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="PDF QA Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF QA Assistant")
st.write("Upload a PDF and ask questions about it.")

# -------------------------
# Session State
# -------------------------

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------
# Models
# -------------------------

embedding_model = OpenAIEmbeddings()

llm = ChatMistralAI(
    model="mistral-small-latest"
)

# -------------------------
# Prompt
# -------------------------

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a PDF QA assistant.

Answer questions only using the content retrieved from the PDF.

Rules:
- Use only the provided context.
- If the answer is not available in the context, reply:
  "The answer is not available in the provided PDF."
- Do not make assumptions.
- Keep answers concise and accurate.
"""
    ),
    (
        "human",
        """
Context:
{context}

Question:
{question}
"""
    )
])

# -------------------------
# PDF Upload
# -------------------------

uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)

# Process only when a NEW PDF is uploaded

if uploaded_file is not None:

    if st.session_state.pdf_name != uploaded_file.name:

        with st.spinner("Processing PDF..."):

            # Save uploaded PDF temporarily

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_pdf:

                temp_pdf.write(uploaded_file.read())
                pdf_path = temp_pdf.name

            # Load PDF

            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            # Split into chunks

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=100
            )

            chunks = splitter.split_documents(documents)

            # Create vector store

            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_model
            )

            # Create retriever

            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 4,
                    "fetch_k": 10,
                    "lambda_mult": 0.5
                }
            )

            st.session_state.retriever = retriever
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.messages = []

        st.success("PDF processed successfully!")

# -------------------------
# Chat History
# -------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -------------------------
# Chat Input
# -------------------------

question = st.chat_input(
    "Ask a question about the PDF..."
)

if question:

    if st.session_state.retriever is None:

        st.warning("Please upload a PDF first.")

    else:

        # User message

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Retrieve relevant chunks

        with st.spinner("Searching PDF..."):

            docs = st.session_state.retriever.invoke(
                question
            )

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            final_prompt = prompt.invoke({
                "context": context,
                "question": question
            })

            response = llm.invoke(final_prompt)

            answer = response.content

        # Assistant message

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })