# PDF RAG Assistant

## 🚀 Live Demo

🔗 **[Launch PDF RAG Assistant](https://rag-application-5fervkppxrmuxgjjbnhddb.streamlit.app/)**

## Overview

PDF RAG Assistant is a Retrieval-Augmented Generation (RAG) application built using LangChain, ChromaDB, OpenAI Embeddings, Mistral AI, and Streamlit.

The project demonstrates how to build a complete RAG pipeline from scratch and then extend it into a user-friendly web application.

The repository contains:

1. **Basic RAG Pipeline**

   * Demonstrates the core concepts of document loading, chunking, embedding generation, vector storage, retrieval, and question answering.
   * Implemented using `create_database.py` and the initial console-based QA application.

2. **Streamlit RAG Application**

   * Production-style interface that allows users to upload PDFs and ask questions through a chat interface.
   * Includes session management and avoids reprocessing the document for every question.

---

# Project Architecture

```text
PDF Document
      │
      ▼
Document Loader
      │
      ▼
Text Chunking
      │
      ▼
OpenAI Embeddings
      │
      ▼
Chroma Vector Database
      │
      ▼
Retriever (MMR Search)
      │
      ▼
Mistral LLM
      │
      ▼
Answer Generation
```

---

# Technologies Used

* Python
* LangChain
* ChromaDB
* OpenAI Embeddings
* Mistral AI
* Streamlit
* PyPDFLoader
* RecursiveCharacterTextSplitter
* dotenv

---

# Part 1: Basic RAG Pipeline

This section demonstrates how a Retrieval-Augmented Generation system works internally.

## File: create_database.py

### Purpose

This script is responsible for:

* Loading PDF documents
* Splitting documents into chunks
* Creating embeddings
* Storing embeddings inside ChromaDB

### Workflow

#### Step 1: Load PDF

```python
docs = PyPDFLoader("chunking/deeplearning.pdf")
loader = docs.load()
```

The PDF document is loaded and converted into LangChain Document objects.

---

#### Step 2: Split Document

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
```

Large documents are divided into smaller chunks.

Benefits:

* Better retrieval quality
* Improved embedding generation
* Reduced context size

---

#### Step 3: Generate Embeddings

```python
embedding_model = OpenAIEmbeddings()
```

Embeddings convert text into numerical vectors that capture semantic meaning.

Example:

```text
Deep Learning
        ↓
[0.23, 0.51, 0.12, ...]
```

---

#### Step 4: Store in ChromaDB

```python
vectorstores = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)
```

The generated embeddings are stored in a vector database for semantic search.

---

# Part 2: Console-Based Question Answering

After creating the vector database, a simple command-line chatbot is used to query the PDF.

### Purpose

This script demonstrates:

* Loading an existing vector database
* Retrieving relevant chunks
* Sending context to the LLM
* Generating answers

---

## Loading Existing Vector Database

```python
vectorstores = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)
```

This loads the previously created Chroma database.

---

## Retriever Configuration

```python
retriever = vectorstores.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)
```

### Why MMR?

MMR (Max Marginal Relevance) improves retrieval diversity.

Benefits:

* Reduces duplicate chunks
* Improves context quality
* Retrieves more informative passages

---

## Prompt Engineering

```python
ChatPromptTemplate.from_messages(...)
```

The prompt ensures that:

* Answers are based only on retrieved content
* No hallucinations occur
* Missing information is explicitly reported

---

## Question Answering Flow

```text
User Question
      │
      ▼
Retriever
      │
      ▼
Relevant Chunks
      │
      ▼
Prompt Template
      │
      ▼
Mistral AI
      │
      ▼
Answer
```

---

# Part 3: Streamlit PDF RAG Application

The final implementation converts the console application into an interactive web application.

---

## Features

### PDF Upload

Users can upload any PDF document directly from the browser.

```python
st.file_uploader(...)
```

---

### Automatic Processing

Uploaded PDFs are:

1. Loaded
2. Split into chunks
3. Embedded
4. Stored in a temporary vector store

without requiring code changes.

---

### Chat Interface

```python
st.chat_input(...)
st.chat_message(...)
```

Provides a conversational experience similar to ChatGPT.

---

### Session State

```python
st.session_state
```

Used to:

* Store retrievers
* Store uploaded PDF information
* Maintain chat history

Benefits:

* Prevents PDF reprocessing
* Improves performance
* Preserves conversation state

---

### Chat History

The application maintains previous questions and answers.

Example:

```text
User: What is Deep Learning?

Assistant: Deep Learning is...

User: What are neural networks?

Assistant: Neural networks are...
```

---

### Loading Indicators

```python
st.spinner(...)
```

Provides feedback while:

* Processing PDFs
* Retrieving chunks
* Generating answers

---

# Differences Between Basic and Final Version

| Feature            | Basic RAG | Streamlit RAG |
| ------------------ | --------- | ------------- |
| Fixed PDF          | Yes       | No            |
| PDF Upload         | No        | Yes           |
| UI                 | Terminal  | Web Interface |
| Chat History       | No        | Yes           |
| Session Management | No        | Yes           |
| Multiple Documents | Limited   | Supported     |
| User Friendly      | Moderate  | High          |

---

# Current Limitations

This project is primarily a text-based RAG system.

Supported:

* Text documents
* Research papers
* Notes
* Documentation
* Books

Partially Supported:

* Text-based tables

Not Fully Supported:

* Images
* Diagrams
* Flowcharts
* Charts
* Graphs
* Visual elements inside PDFs

To support these features, a Multimodal RAG architecture would be required.

---

# Future Improvements

* Multimodal PDF Processing
* Source Citations
* Streaming Responses
* Conversation Memory
* Multi-PDF Support
* Hybrid Search
* Reranking Models
* User Authentication
* Cloud Deployment

---

# Installation

```bash
pip install streamlit
pip install langchain
pip install langchain-openai
pip install langchain-chroma
pip install langchain-community
pip install langchain-text-splitters
pip install langchain-mistralai
pip install python-dotenv
pip install pypdf
```

---

# Running the Project

## Step 1: Create Vector Database

```bash
python create_database.py
```

---

## Step 2: Run Console RAG

```bash
python main.py
```

---

## Step 3: Run Streamlit Application

```bash
streamlit run app.py
```

---

# Learning Outcomes

This project demonstrates practical implementation of:

* Retrieval-Augmented Generation (RAG)
* Semantic Search
* Vector Databases
* Document Chunking
* Embedding Models
* Prompt Engineering
* LangChain Framework
* LLM Integration
* Streamlit UI Development

---

# Author

Sahithya

A PDF-based RAG chatbot that enables users to upload documents and ask context-aware questions using semantic retrieval and LLM-powered answer generation.
