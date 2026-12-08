#document loader
#split the data into chunks
#create embeddigs for those chunks
#store embeddings in vector store

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
#loading env api keys
load_dotenv()

docs=PyPDFLoader("chunking/deeplearning.pdf")
loader=docs.load()

splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)
chunks=splitter.split_documents(loader)

embedding_model=OpenAIEmbeddings()

vectorstores=Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

