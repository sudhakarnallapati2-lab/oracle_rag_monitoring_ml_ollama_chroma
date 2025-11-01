import os
try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
except Exception:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
# Use Chroma via langchain_community wrapper
from langchain_community.vectorstores import Chroma

from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.schema import Document
from langchain.embeddings import HuggingFaceEmbeddings


VECTOR_DIR = 'chroma_db'

def build_chroma_from_texts(texts, persist_path='chroma_db'):
    from langchain_community.vectorstores import Chroma
    from langchain.docstore.document import Document

    docs = [Document(page_content=text) for text in texts]

    # ✅ Use Hugging Face embeddings instead of ONNXMiniLM
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    db = Chroma.from_documents(docs, embeddings, persist_directory=persist_path)
    return db


def load_chroma(persist_path=VECTOR_DIR):
    embeddings = OllamaEmbeddings(model='nomic-embed-text')
    db = Chroma(persist_directory=persist_path, embedding_function=embeddings)
    return db

def get_ollama_qa(db):
    retriever = db.as_retriever(search_kwargs={'k':3})
    llm = Ollama(model='llama3')
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
    return qa
